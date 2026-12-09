// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND3 against the reference: winds from calm to 40 m/s from random
// directions, depths from 0.5 to 1000 m, sweep ranges that cover the circle,
// wrap around or are empty, open water and sea ice, and the test point
// accumulation into PLWNDS (TESTFL), with the test output of ITEST 90 at 15
// and 40 m/s for sweeps that do not wrap around.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swind3.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void swind3_(const float* spcsig, const float* thetaw, const float* kwave, float* imatra,
                        float* genc0, const int* idcmin, const int* idcmax, const float* ac2,
                        const float* ufric, const float* fpm, float* plwnds, const int* isstop,
                        const float* spcdir, const int* anywnd, const float* aiceloc);

namespace barracuda::swan {
namespace {

TEST(Swind3, MatchesReference) {
    model::Modules m{};
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(45, "swind3_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 45;
    m.ocpcomm4.prtest = 45;
    int printed = 0;
    const test::SpectralGrid grid = test::spectral_grid(m, 36, 32);
    auto& c3 = m.swcomm3;
    c3.mcgrd = 4;
    c3.kcgrd(1) = 3;
    c3.pwind(16) = 1.28F;
    c3.pwind(9) = c3.pwind(16) / c3.rho;
    m.swcomm4.nptst = 1;
    m.swcomm4.iptst = 1;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto mdc = static_cast<std::size_t>(grid.mdc);
    const auto msc = static_cast<std::size_t>(grid.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::uniform_int_distribution<int> stop(0, grid.msc);

    for (const float depth : {0.5F, 3.F, 20.F, 1000.F}) {
        const std::vector<float> depths(model::Swcomm3::micmax, depth);
        const test::Dispersion waves = test::dispersion(m, io, grid, depths);
        for (const float u10 : {0.F, 2.F, 8.F, 15.F, 25.F, 40.F}) {
            for (const bool ice : {false, true}) {
                for (const bool testfl : {false, true}) {
                    m.swcomm4.testfl = testfl;
                    m.ocpcomm4.itest = u10 == 15.F || u10 == 40.F ? 90 : 0;
                    c3.icewind = unit(rng);
                    const float aiceloc = ice ? unit(rng) : 0.F;
                    // A NaN wind direction with ice and test output at 40 m/s: its
                    // NaN input is dropped by MAX(0.,...).
                    const float drawn = c3.pi2 * unit(rng);
                    const float thetaw = u10 == 40.F && ice && testfl ? differential::kNaN : drawn;
                    const float ufric = test::friction_velocity(u10);
                    const float fpm = ufric > 0.F ? c3.grav / (28.F * ufric) : 0.F;
                    std::vector<float> ac2;
                    for (std::size_t ic = 0; ic < mcgrd; ++ic) {
                        const std::vector<float> spectrum =
                            test::jonswap(m, grid, 0.2F + 6.F * unit(rng), 0.06F + 0.3F * unit(rng),
                                          c3.pi2 * unit(rng), 2.F + 6.F * unit(rng), rng);
                        ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
                    }
                    test::Sweep sweep = test::sweep(grid.mdc, grid.msc, rng);
                    if (m.ocpcomm4.itest > 0) {
                        // The test output runs over the sweep's directions as
                        // they are, which for one that wraps around reads PLWNDS
                        // before its first direction: SWAN leaves that undefined.
                        for (int& low : sweep.idcmin) {
                            low = std::max(low, 1);
                        }
                    }
                    const int isstop = stop(rng);
                    test::Logicals anywnd(mdc);
                    for (std::size_t id = 0; id < mdc; ++id) {
                        anywnd.set(id, unit(rng) < 0.7F);
                    }
                    std::vector<float> imatra = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                    std::vector<float> genc0 = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                    std::vector<float> plwnds = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                    std::vector<float> imatra_ref = imatra;
                    std::vector<float> genc0_ref = genc0;
                    std::vector<float> plwnds_ref = plwnds;

                    differential::store(m);
                    swind3(m, io, grid.spcsig.data(), thetaw, waves.kwave.data(), imatra.data(),
                           genc0.data(), sweep.idcmin.data(), sweep.idcmax.data(), ac2.data(),
                           ufric, fpm, plwnds.data(), isstop, grid.spcdir.data(), anywnd.port(),
                           aiceloc);
                    swind3_(grid.spcsig.data(), &thetaw, waves.kwave.data(), imatra_ref.data(),
                            genc0_ref.data(), sweep.idcmin.data(), sweep.idcmax.data(), ac2.data(),
                            &ufric, &fpm, plwnds_ref.data(), &isstop, grid.spcdir.data(),
                            anywnd.ref(), &aiceloc);
                    const auto where = testing::Message()
                                       << "depth " << depth << ", U10 " << u10 << ", ice " << ice
                                       << ", TESTFL " << testfl;
                    EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << where;
                    EXPECT_EQ(differential::mismatches<float>(genc0, genc0_ref), "") << where;
                    EXPECT_EQ(differential::mismatches<float>(plwnds, plwnds_ref), "") << where;

                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                    const auto [port_text, reference_text] = print.appended();
                    EXPECT_EQ(port_text, reference_text) << where;
                    printed += port_text.empty() ? 0 : 1;
                }
            }
        }
    }
    EXPECT_GT(printed, 0);
}

}  // namespace
}  // namespace barracuda::swan
