// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FILSIN against the reference: wind input of either sign, sweep ranges that
// cover the circle, wrap around or are empty, with and without ZIEGER, random
// wind masks, open water and sea ice with any ICEWIND, and the test point
// accumulation into PLWNDS (TESTFL with ITEST 0, which writes nothing).

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/filsin.hpp"
#include "physics/spectral_inputs.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

// gfortran's name for the module procedure.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __sdsbabanin_MOD_filsin(const float* memsin, const int* idcmin, const int* idcmax,
                                        float* imatra, const int* anywnd, float* plwnds,
                                        const int* isstop, float* genc0, const float* aiceloc);

namespace barracuda::swan {
namespace {

TEST(Filsin, MatchesReference) {
    model::Modules m{};
    fortran::Io io;
    const test::SpectralGrid grid = test::spectral_grid(m, 36, 32);
    auto& c3 = m.swcomm3;
    c3.mcgrd = 4;
    c3.kcgrd(1) = 3;
    m.swcomm4.nptst = 3;
    m.swcomm4.iptst = 2;

    std::mt19937 rng(1584);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> stop(0, grid.msc);
    const auto mdc = static_cast<std::size_t>(grid.mdc);
    const auto msc = static_cast<std::size_t>(grid.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    const auto nptst = static_cast<std::size_t>(m.swcomm4.nptst);

    for (const bool zieger : {false, true}) {
        c3.zieger = zieger;
        for (const bool testfl : {false, true}) {
            m.swcomm4.testfl = testfl;
            for (const bool ice : {false, true}) {
                for (int sample = 0; sample < 20; ++sample) {
                    c3.icewind = unit(rng);
                    const float aiceloc = ice ? unit(rng) : 0.F;
                    test::Logicals anywnd(mdc);
                    for (std::size_t id = 0; id < mdc; ++id) {
                        anywnd.set(id, sample % 4 == 0 || unit(rng) < 0.6F);
                    }
                    const test::Sweep sweep = test::sweep(grid.mdc, grid.msc, rng);
                    const int isstop = stop(rng);
                    const std::vector<float> memsin =
                        test::uniform(rng, mdc * msc * mcgrd, -1.E-3F, 1.E-3F);
                    std::vector<float> imatra = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                    std::vector<float> genc0 = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                    std::vector<float> plwnds =
                        test::uniform(rng, mdc * msc * nptst, -1.E-3F, 1.E-3F);
                    std::vector<float> imatra_ref = imatra;
                    std::vector<float> genc0_ref = genc0;
                    std::vector<float> plwnds_ref = plwnds;

                    differential::store(m);
                    filsin(m, io, memsin.data(), sweep.idcmin.data(), sweep.idcmax.data(),
                           imatra.data(), anywnd.port(), plwnds.data(), isstop, genc0.data(),
                           aiceloc);
                    __sdsbabanin_MOD_filsin(memsin.data(), sweep.idcmin.data(), sweep.idcmax.data(),
                                            imatra_ref.data(), anywnd.ref(), plwnds_ref.data(),
                                            &isstop, genc0_ref.data(), &aiceloc);
                    const auto where = testing::Message()
                                       << "ZIEGER " << zieger << ", TESTFL " << testfl
                                       << ", AICELOC " << aiceloc << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << where;
                    EXPECT_EQ(differential::mismatches<float>(genc0, genc0_ref), "") << where;
                    EXPECT_EQ(differential::mismatches<float>(plwnds, plwnds_ref), "") << where;

                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
