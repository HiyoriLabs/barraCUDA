// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSSB against the reference, with the central (CSS 0), blended and upwind
// (1) schemes, several CFL limits, ISSTOP at the highest, the lowest or a
// middle frequency, and direction ranges that may wrap around the circle or
// be empty. In the first sample of each case half the bins are exactly at
// the CFL limit; in the second there is no spatial propagation, so the CFL
// number divides by the floor 1E-20. The velocities are sometimes zero of
// either sign. IMATRA and TRAC0 start from zero or from earlier terms, and
// ANYBLK from garbage.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/strssb.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void strssb_(const int* iddlow, const int* iddtop, const int* idcmin, const int* idcmax,
                        const int* isstop, const float* cax, const float* cay, const float* cas,
                        const float* ac2, const float* spcsig, float* imatra, int* anyblk,
                        const float* rdx, const float* rdy, float* trac0);

namespace barracuda::swan {
namespace {

TEST(Strssb, MatchesReference) {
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
    // Mostly in [-2, 2], but sometimes zero of either sign.
    const auto velocity = [&] {
        const float u = unit(rng);
        if (u < 0.05F) {
            return 0.F;
        }
        if (u < 0.1F) {
            return -0.F;
        }
        return uniform(-2.F, 2.F);
    };

    constexpr int mtrnp = model::Swcomm3::mtrnp;
    constexpr int micmax = model::Swcomm3::micmax;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const auto bins = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    // Frequencies from 0.04 Hz, 10% apart.
    std::vector<float> spcsig(static_cast<std::size_t>(msc));
    for (std::size_t is = 0; is < spcsig.size(); ++is) {
        spcsig[is] = 6.2831855F * 0.04F * std::pow(1.1F, static_cast<float>(is));
    }
    // The frequency step of STRSSB at IS.
    const auto step = [&](int is) {
        const auto sigma = [&](int i) { return spcsig[static_cast<std::size_t>(i - 1)]; };
        if (is == 1) {
            return sigma(2) - sigma(1);
        }
        if (is == msc) {
            return sigma(msc) - sigma(msc - 1);
        }
        return 0.5F * (sigma(is + 1) - sigma(is - 1));
    };
    const auto velocities = bins * static_cast<std::size_t>(c3.icmax);
    std::vector<float> cax(velocities), cay(velocities), cas(velocities);
    std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd));
    std::vector<float> rdx(micmax), rdy(micmax);
    std::vector<int> idcmin(static_cast<std::size_t>(msc)), idcmax(static_cast<std::size_t>(msc));
    constexpr std::size_t max_bins = std::size_t{36} * 12;
    std::array<bool, max_bins> anyblk{};
    std::vector<int> anyblk_ref(bins);
    std::vector<int> anyblk_port(bins);
    int at_limit = 0;
    int blocked = 0;
    int swept = 0;

    for (const float css : {0.F, 0.5F, 1.F}) {
        c3.pnums(7) = css;
        // Powers of 2, so that a CFL number can equal them exactly.
        for (const float cflmax : {0.5F, 1.F, 4.F}) {
            c3.pnums(19) = cflmax;
            for (int sample = 0; sample < 8; ++sample) {
                for (std::size_t i = 0; i < velocities; ++i) {
                    cax[i] = velocity();
                    cay[i] = velocity();
                    cas[i] = velocity();
                }
                for (float& a : ac2) {
                    a = fraction();
                }
                // NaN velocities in x in one sample, which make TX NaN, and
                // MAX(1.E-20,(TX+TY)) drops.
                if (sample == 5) {
                    for (std::size_t i = 0; i < velocities; i += 7) {
                        cax[i] = differential::kNaN;
                    }
                }
                // The coefficients of the spatial derivative, sometimes
                // negative; none in the second sample.
                for (std::size_t i = 0; i < rdx.size(); ++i) {
                    rdx[i] = sample == 1 ? 0.F : uniform(-5.F, 20.F);
                    rdy[i] = sample == 1 ? 0.F : uniform(-5.F, 20.F);
                }
                const int isstop =
                    sample % 4 == 3
                        ? 1
                        : (sample % 4 == 2
                               ? 2 + static_cast<int>(rng() % static_cast<unsigned>(msc - 2))
                               : msc);
                for (std::size_t is = 0; is < idcmin.size(); ++is) {
                    idcmin[is] =
                        static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
                    idcmax[is] =
                        idcmin[is] - 1 + static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                }
                const int iddlow = idcmin[0];
                const int iddtop = idcmax[0];
                // The bins of the sweep, as (ID, IS).
                const auto in_sweep = [&](const auto& visit) {
                    for (int is = 1; is <= isstop; ++is) {
                        const auto i = static_cast<std::size_t>(is - 1);
                        for (int iddum = idcmin[i]; iddum <= idcmax[i]; ++iddum) {
                            visit(((iddum - 1 + mdc) % mdc) + 1, is);
                        }
                    }
                };
                if (sample == 0) {
                    // TX + TY is |CAX|, and |CAS|/DS is CFLMAX times that.
                    rdx[0] = 1.F;
                    rdx[1] = 0.F;
                    rdy[0] = 0.F;
                    rdy[1] = 0.F;
                    in_sweep([&](int id, int is) {
                        if ((id + is) % 2 == 0) {
                            const auto k =
                                static_cast<std::size_t>(id - 1) +
                                (static_cast<std::size_t>(mdc) * static_cast<std::size_t>(is - 1));
                            cax[k] = (std::abs(cas[k]) / step(is)) / cflmax;
                            at_limit += cax[k] > 0.F ? 1 : 0;
                        }
                    });
                }
                for (std::size_t i = 0; i < bins; ++i) {
                    anyblk.at(i) = unit(rng) < 0.5F;
                    anyblk_ref[i] = anyblk.at(i) ? 1 : 0;
                }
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
                std::vector<float> imatra = draw(bins);
                std::vector<float> trac0 = draw(bins * static_cast<std::size_t>(mtrnp));
                std::vector<float> imatra_ref = imatra;
                std::vector<float> trac0_ref = trac0;

                differential::store(m);
                strssb(m, io, iddlow, iddtop, idcmin.data(), idcmax.data(), isstop, cax.data(),
                       cay.data(), cas.data(), ac2.data(), spcsig.data(), imatra.data(),
                       anyblk.data(), rdx.data(), rdy.data(), trac0.data());
                strssb_(&iddlow, &iddtop, idcmin.data(), idcmax.data(), &isstop, cax.data(),
                        cay.data(), cas.data(), ac2.data(), spcsig.data(), imatra_ref.data(),
                        anyblk_ref.data(), rdx.data(), rdy.data(), trac0_ref.data());
                for (std::size_t i = 0; i < bins; ++i) {
                    anyblk_port[i] = anyblk.at(i) ? 1 : 0;
                    blocked += anyblk_ref[i];
                }
                in_sweep([&](int /*id*/, int /*is*/) { ++swept; });
                const auto label = ::testing::Message() << "CSS " << css << ", CFLMAX " << cflmax
                                                        << ", sample " << sample;
                EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "")
                    << "IMATRA, " << label;
                EXPECT_EQ(differential::mismatches<float>(trac0, trac0_ref), "")
                    << "TRAC0, " << label;
                EXPECT_EQ(differential::mismatches<int>(anyblk_port, anyblk_ref), "")
                    << "ANYBLK, " << label;
                model::Modules after{};
                differential::load(after);
                EXPECT_TRUE(differential::differences(m, after).empty()) << label;
            }
        }
    }
    // Bins on the limit, above it and below it were all tried.
    EXPECT_GT(at_limit, 100);
    EXPECT_GT(blocked, 1000);
    EXPECT_GT(swept - blocked, 1000);
}

}  // namespace
}  // namespace barracuda::swan
