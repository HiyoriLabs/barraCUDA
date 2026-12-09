// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSD against the reference, on the full circle and on a sector, with
// central, blended and upwind differences (PNUMS(6) 0, 0.5 and 1), over
// direction ranges that may wrap around the circle or be empty. The
// velocities CAD include zeros of both signs and values within and at 1e-8
// of zero; the matrices start from zero or from earlier terms.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/strsd.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void strsd_(const float* dd, const int* idcmin, const int* idcmax, const float* cad,
                       float* imatla, float* imatda, float* imatua, float* imatra, const float* ac2,
                       const int* isstop, const int* anybin, float* leakc1, float* trac0,
                       float* trac1);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imatla, imatda, imatua, imatra, leakc1, trac0, trac1;
};

TEST(Strsd, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.msc = 12;
    c3.icmax = 5;
    c3.mcgrd = 10;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    const auto velocity = [&] {
        const float u = unit(rng);
        const float sign = unit(rng) < 0.5F ? -1.F : 1.F;
        if (u < 0.15F) {
            return sign * 0.F;
        }
        if (u < 0.25F) {
            return sign * uniform(0.F, 1.E-8F);
        }
        if (u < 0.3F) {
            return sign * 1.E-8F;
        }
        return uniform(-0.5F, 0.5F);
    };
    std::uniform_int_distribution<int> point(2, c3.mcgrd);

    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<int> idcmin(msc), idcmax(msc);

    constexpr std::size_t max_bins = std::size_t{36} * 12;
    std::size_t zero_edges = 0;
    for (const int mdc : {36, 30}) {
        c3.mdc = mdc;
        const float dd = 6.2831855F / static_cast<float>(mdc);
        const auto bins = static_cast<std::size_t>(mdc) * msc;
        ASSERT_LE(bins, max_bins);
        std::vector<float> cad(bins * static_cast<std::size_t>(c3.icmax));
        for (float& c : cad) {
            c = velocity();
        }
        // Zero velocities of either sign at both edges of a sector, at half
        // the frequencies.
        const auto mdc_size = static_cast<std::size_t>(mdc);
        for (std::size_t is = 0; is < msc; is += 2) {
            const float zero = is % 4 == 0 ? 0.F : -0.F;
            cad[is * mdc_size] = zero;
            cad[(is * mdc_size) + mdc_size - 1] = zero;
        }
        std::vector<float> ac2(bins * mcgrd);
        for (float& ac : ac2) {
            ac = unit(rng);
        }
        std::array<bool, max_bins> anybin{};
        std::vector<int> anybin_ref(bins);

        for (const bool fulcir : {true, false}) {
            c3.fulcir = fulcir;
            for (const float pnums6 : {0.F, 0.5F, 1.F}) {
                c3.pnums(6) = pnums6;
                for (int sample = 0; sample < 8; ++sample) {
                    c3.kcgrd(1) = point(rng);
                    for (std::size_t is = 0; is < msc; ++is) {
                        idcmin[is] =
                            static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
                        idcmax[is] = idcmin[is] - 1 +
                                     static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                    }
                    const int isstop = static_cast<int>(rng() % (msc + 1));
                    for (std::size_t i = 0; i < bins; ++i) {
                        anybin.at(i) = unit(rng) < 0.7F;
                        anybin_ref[i] = anybin.at(i) ? 1 : 0;
                    }
                    // Zero velocities at the edges of a sector, where LEAKC1
                    // keeps its earlier value.
                    for (std::size_t is = 0;
                         !fulcir && sample % 2 == 1 && is < static_cast<std::size_t>(isstop);
                         ++is) {
                        for (int iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
                            const auto id = static_cast<std::size_t>((iddum - 1 + mdc) % mdc);
                            const std::size_t i = id + (is * mdc_size);
                            if ((id == 0 || id == mdc_size - 1) && anybin.at(i) && cad[i] == 0.F) {
                                ++zero_edges;
                            }
                        }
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
                    const auto trac_size = bins * static_cast<std::size_t>(mtrnp);
                    Matrices port{draw(bins), draw(bins),      draw(bins),     draw(bins),
                                  draw(bins), draw(trac_size), draw(trac_size)};
                    Matrices ref = port;

                    differential::store(m);
                    strsd(m, io, dd, idcmin.data(), idcmax.data(), cad.data(), port.imatla.data(),
                          port.imatda.data(), port.imatua.data(), port.imatra.data(), ac2.data(),
                          isstop, anybin.data(), port.leakc1.data(), port.trac0.data(),
                          port.trac1.data());
                    strsd_(&dd, idcmin.data(), idcmax.data(), cad.data(), ref.imatla.data(),
                           ref.imatda.data(), ref.imatua.data(), ref.imatra.data(), ac2.data(),
                           &isstop, anybin_ref.data(), ref.leakc1.data(), ref.trac0.data(),
                           ref.trac1.data());
                    const auto label = ::testing::Message()
                                       << "MDC " << mdc << ", FULCIR " << fulcir << ", PNUMS(6) "
                                       << pnums6 << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(port.imatla, ref.imatla), "")
                        << "IMATLA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                        << "IMATDA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatua, ref.imatua), "")
                        << "IMATUA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                        << "IMATRA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.leakc1, ref.leakc1), "")
                        << "LEAKC1, " << label;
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
    }
    EXPECT_GT(zero_edges, 0U);
}

}  // namespace
}  // namespace barracuda::swan
