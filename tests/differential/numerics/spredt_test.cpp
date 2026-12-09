// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPREDT against the reference, for every sweep, with direction counts that
// do and do not split evenly into quadrants:
// - on a regular grid, the explicit estimate over the bins of ANYBIN between
//   IDCMIN and IDCMAX, which may wrap around the circle, up to ISSTOP;
// - on a curvilinear grid (OPTG 3 and CCURV), every bin of the sweep's
//   quadrant, in Cartesian and in spherical coordinates;
// each with and without obstacles (NUMOBS) and with ACUPDA on and off.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/spredt.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void spredt_(const int* swpdir, float* ac2, const float* cax, const float* cay,
                        const int* idcmin, const int* idcmax, const int* isstop, const int* anybin,
                        const float* xcgrid, const float* ycgrid, const float* rdx,
                        const float* rdy, const float* obredf);

namespace barracuda::swan {
namespace {

struct Grid {
    int optg;
    bool ccurv;
    int kspher;
};

TEST(Spredt, MatchesReference) {
    model::Modules m{};
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c3.msc = 12;
    c3.mxc = 6;
    c3.myc = 5;
    c3.mcgrd = 10;
    c3.degrad = 0.017453292F;
    c4.lendeg = 111198.75F;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    // Mostly in (0, 1], but sometimes exactly 0 or 1.
    const auto fraction = [&] {
        const float u = unit(rng);
        return u < 0.125F ? 0.F : (u < 0.25F ? 1.F : u);
    };
    std::uniform_int_distribution<int> point(2, c3.mcgrd);
    std::uniform_int_distribution<int> grid_x(1, c3.mxc);
    std::uniform_int_distribution<int> grid_y(1, c3.myc);

    constexpr int micmax = model::Swcomm3::micmax;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> xcgrid(static_cast<std::size_t>(c3.mxc * c3.myc));
    std::vector<float> ycgrid(xcgrid.size());
    for (std::size_t i = 0; i < xcgrid.size(); ++i) {
        xcgrid[i] = uniform(-60.F, 60.F);
        ycgrid[i] = uniform(-60.F, 60.F);
    }
    std::vector<float> rdx(micmax), rdy(micmax);
    std::vector<int> idcmin(msc), idcmax(msc);

    constexpr std::size_t max_bins = std::size_t{36} * 12;
    for (const int mdc : {36, 30, 3}) {
        c3.mdc = mdc;
        const auto bins = static_cast<std::size_t>(mdc) * msc;
        ASSERT_LE(bins, max_bins);
        std::vector<float> cax(bins * micmax), cay(bins * micmax);
        for (std::size_t i = 0; i < cax.size(); ++i) {
            cax[i] = uniform(-15.F, 15.F);
            cay[i] = uniform(-15.F, 15.F);
        }
        std::vector<float> ac2_initial(bins * mcgrd);
        for (float& ac : ac2_initial) {
            ac = fraction();
        }
        std::vector<float> obredf(bins * 2);
        for (float& tcf : obredf) {
            tcf = fraction();
        }
        std::array<bool, max_bins> anybin{};
        std::vector<int> anybin_ref(bins);

        for (int swpdir = 1; swpdir <= 4; ++swpdir) {
            // Regular, regular with only one of OPTG 3 and CCURV, then
            // curvilinear in Cartesian and in spherical coordinates.
            for (const auto [optg, ccurv, kspher] :
                 {Grid{1, false, 0}, Grid{1, true, 0}, Grid{3, false, 0}, Grid{3, true, 0},
                  Grid{3, true, 1}}) {
                c2.optg = optg;
                c2.ccurv = ccurv;
                c4.kspher = kspher;
                for (const int numobs : {0, 2}) {
                    c3.numobs = numobs;
                    for (const bool acupda : {false, true}) {
                        c3.acupda = acupda;
                        c2.yoffs = uniform(-10.F, 10.F);
                        // The stencil: the centre and its two upwind points,
                        // distinct on the curvilinear grid too.
                        c3.kcgrd(1) = point(rng);
                        c3.kcgrd(2) = point(rng);
                        c3.kcgrd(3) = point(rng);
                        c3.ixcgrd(1) = grid_x(rng);
                        c3.iycgrd(1) = grid_y(rng);
                        for (const int ic : {2, 3}) {
                            do {
                                c3.ixcgrd(ic) = grid_x(rng);
                                c3.iycgrd(ic) = grid_y(rng);
                            } while (c3.ixcgrd(ic) == c3.ixcgrd(1) &&
                                     c3.iycgrd(ic) == c3.iycgrd(1));
                        }
                        for (std::size_t ic = 0; ic < static_cast<std::size_t>(micmax); ++ic) {
                            const float sx = unit(rng) < 0.5F ? -1.F : 1.F;
                            const float sy = unit(rng) < 0.5F ? -1.F : 1.F;
                            rdx[ic] = sx * uniform(0.002F, 0.02F);
                            rdy[ic] = sy * uniform(0.002F, 0.02F);
                        }
                        // Direction ranges that may wrap around the circle, or
                        // be empty.
                        for (std::size_t is = 0; is < msc; ++is) {
                            idcmin[is] = static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) -
                                         (mdc / 2);
                            idcmax[is] = idcmin[is] - 1 +
                                         static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                        }
                        const int isstop = static_cast<int>(rng() % (msc + 1));
                        for (std::size_t i = 0; i < bins; ++i) {
                            anybin.at(i) = unit(rng) < 0.7F;
                            anybin_ref[i] = anybin.at(i) ? 1 : 0;
                        }

                        differential::store(m);
                        std::vector<float> ac2 = ac2_initial;
                        // With obstacles, a NaN density at the first upwind
                        // point, which MAX(0.,(FAC_A+FAC_B)) drops.
                        if (numobs > 0) {
                            ac2[(static_cast<std::size_t>(c3.kcgrd(2) - 1) * bins) + (bins / 2)] =
                                differential::kNaN;
                        }
                        std::vector<float> ac2_ref = ac2;
                        spredt(m, io, swpdir, ac2.data(), cax.data(), cay.data(), idcmin.data(),
                               idcmax.data(), isstop, anybin.data(), xcgrid.data(), ycgrid.data(),
                               rdx.data(), rdy.data(), obredf.data());
                        spredt_(&swpdir, ac2_ref.data(), cax.data(), cay.data(), idcmin.data(),
                                idcmax.data(), &isstop, anybin_ref.data(), xcgrid.data(),
                                ycgrid.data(), rdx.data(), rdy.data(), obredf.data());
                        EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "")
                            << "MDC " << mdc << ", sweep " << swpdir << ", OPTG " << optg
                            << ", CCURV " << ccurv << ", KSPHER " << kspher << ", NUMOBS " << numobs
                            << ", ACUPDA " << acupda;
                        model::Modules after{};
                        differential::load(after);
                        EXPECT_TRUE(differential::differences(m, after).empty());
                    }
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
