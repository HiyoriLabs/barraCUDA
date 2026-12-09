// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSSI against the reference, with the central (CSS 0), blended and upwind
// (1) schemes, over direction ranges that may wrap around the circle or be
// empty, and frequency ranges that may be empty (ISCMIN 0) or reach the
// lowest and the highest frequency. The velocities are sometimes exactly at
// the thresholds of the upwind scheme, 1E-8 and -1E-8, or zero of either
// sign. The matrices start from zero or from earlier terms.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/strssi.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void strssi_(const float* spcsig, const float* cas, float* imat5l, float* imatda,
                        float* imat6u, const int* anybin, float* imatra, const float* ac2,
                        const int* iscmin, const int* iscmax, const int* iddlow, const int* iddtop,
                        float* trac0, float* trac1);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imat5l, imatda, imat6u, imatra, trac0, trac1;
};

TEST(Strssi, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 12;
    c3.icmax = 5;
    c3.mcgrd = 10;
    c3.kcgrd(1) = 7;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    // Mostly in (0, 1], but sometimes exactly 0 or 1.
    const auto fraction = [&] {
        const float u = unit(rng);
        return u < 0.125F ? 0.F : (u < 0.25F ? 1.F : u);
    };
    // Mostly in [-2, 2], but sometimes at a threshold or zero.
    const auto velocity = [&] {
        const float u = unit(rng);
        if (u < 0.05F) {
            return 1.E-8F;
        }
        if (u < 0.1F) {
            return -1.E-8F;
        }
        if (u < 0.15F) {
            return 0.F;
        }
        if (u < 0.2F) {
            return -0.F;
        }
        return uniform(-2.F, 2.F);
    };

    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const auto bins = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    // Frequencies from 0.04 Hz, 10% apart.
    std::vector<float> spcsig(static_cast<std::size_t>(msc));
    for (std::size_t is = 0; is < spcsig.size(); ++is) {
        spcsig[is] = 6.2831855F * 0.04F * std::pow(1.1F, static_cast<float>(is));
    }
    std::vector<float> cas(bins * static_cast<std::size_t>(c3.icmax));
    std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd));
    constexpr std::size_t max_bins = std::size_t{36} * 12;
    std::array<bool, max_bins> anybin{};
    std::vector<int> anybin_ref(bins);
    std::vector<int> iscmin(static_cast<std::size_t>(mdc)), iscmax(static_cast<std::size_t>(mdc));

    for (const float css : {0.F, 0.5F, 1.F}) {
        c3.pnums(7) = css;
        for (int sample = 0; sample < 8; ++sample) {
            for (float& c : cas) {
                c = velocity();
            }
            for (float& a : ac2) {
                a = fraction();
            }
            for (std::size_t i = 0; i < bins; ++i) {
                anybin.at(i) = unit(rng) < 0.7F;
                anybin_ref[i] = anybin.at(i) ? 1 : 0;
            }
            // No frequencies, or from ISCMIN to ISCMAX, which may be empty;
            // in some directions all of them.
            for (std::size_t id = 0; id < iscmin.size(); ++id) {
                const int lo = static_cast<int>(rng() % static_cast<unsigned>(msc + 1));
                iscmin[id] = lo;
                iscmax[id] =
                    lo == 0
                        ? 0
                        : lo - 1 + static_cast<int>(rng() % static_cast<unsigned>(msc - lo + 2));
                if (id % 6 == 0) {
                    iscmin[id] = 1;
                    iscmax[id] = msc;
                }
            }
            const int iddlow = static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
            const int iddtop =
                iddlow - 1 + static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
            // As ACTION leaves them, or with earlier terms.
            const auto draw = [&](std::size_t size) {
                std::vector<float> a(size, 0.F);
                if (sample % 2 == 1) {
                    for (float& x : a) {
                        x = uniform(-1.F, 1.F);
                    }
                }
                return a;
            };
            const auto trac_size = bins * static_cast<std::size_t>(mtrnp);
            Matrices port{draw(bins), draw(bins),      draw(bins),
                          draw(bins), draw(trac_size), draw(trac_size)};
            Matrices ref = port;

            differential::store(m);
            strssi(m, io, spcsig.data(), cas.data(), port.imat5l.data(), port.imatda.data(),
                   port.imat6u.data(), anybin.data(), port.imatra.data(), ac2.data(), iscmin.data(),
                   iscmax.data(), iddlow, iddtop, port.trac0.data(), port.trac1.data());
            strssi_(spcsig.data(), cas.data(), ref.imat5l.data(), ref.imatda.data(),
                    ref.imat6u.data(), anybin_ref.data(), ref.imatra.data(), ac2.data(),
                    iscmin.data(), iscmax.data(), &iddlow, &iddtop, ref.trac0.data(),
                    ref.trac1.data());
            const auto label = ::testing::Message() << "CSS " << css << ", sample " << sample;
            EXPECT_EQ(differential::mismatches<float>(port.imat5l, ref.imat5l), "")
                << "IMAT5L, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                << "IMATDA, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.imat6u, ref.imat6u), "")
                << "IMAT6U, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                << "IMATRA, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
                << "TRAC0, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.trac1, ref.trac1), "")
                << "TRAC1, " << label;
            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty()) << label;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
