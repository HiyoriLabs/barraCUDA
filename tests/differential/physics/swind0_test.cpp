// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND0 against the reference: winds from calm to 40 m/s from random
// directions on a grid up to 2 Hz (so the input is reduced above 1 Hz),
// linear growth coefficients around SWAN's default, sweep ranges that cover
// the circle, wrap around or are empty, open water and sea ice, and the test
// point output into PLWNDS (TESTFL), with the test output of ITEST 130 at
// 15 m/s.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "fortran/io.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swind0.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void swind0_(const int* idcmin, const int* idcmax, const int* isstop,
                        const float* spcsig, const float* thetaw, const int* anywnd,
                        const float* ufric, float* fpm, float* plwnds, float* imatra,
                        const float* spcdir, float* genc0, const float* kwave,
                        const float* aiceloc);

namespace barracuda::swan {
namespace {

TEST(Swind0, MatchesReference) {
    model::Modules m{};
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(45, "swind0_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 45;
    m.ocpcomm4.prtest = 45;
    int printed = 0;
    const test::SpectralGrid grid = test::spectral_grid(m, 36, 40, 0.04F, 2.F);
    auto& c3 = m.swcomm3;
    c3.mcgrd = 4;
    c3.kcgrd(1) = 3;
    c3.pwind(16) = 1.28F;
    c3.pwind(17) = c3.rho;
    m.swcomm4.nptst = 1;
    m.swcomm4.iptst = 1;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto mdc = static_cast<std::size_t>(grid.mdc);
    const auto msc = static_cast<std::size_t>(grid.msc);
    std::uniform_int_distribution<int> stop(0, grid.msc);
    const std::vector<float> depths(model::Swcomm3::micmax, 20.F);
    const test::Dispersion waves = test::dispersion(m, io, grid, depths);

    // A NaN growth coefficient makes the input NaN, which its MAX(0.,...)
    // drops.
    for (const float agrow : {0.0015F, 1.E-4F, 1.E-2F, differential::kNaN}) {
        c3.pwind(31) = agrow;
        for (const float u10 : {0.F, 2.F, 8.F, 15.F, 25.F, 40.F}) {
            for (int sample = 0; sample < 8; ++sample) {
                const bool ice = sample % 2 == 1;
                const bool testfl = sample / 2 % 2 == 1;
                m.swcomm4.testfl = testfl;
                m.ocpcomm4.itest = u10 == 15.F ? 130 : 0;
                c3.icewind = unit(rng);
                const float aiceloc = ice ? unit(rng) : 0.F;
                const float thetaw = c3.pi2 * unit(rng);
                const float ufric = test::friction_velocity(u10);
                const test::Sweep sweep = test::sweep(grid.mdc, grid.msc, rng);
                const int isstop = stop(rng);
                test::Logicals anywnd(mdc);
                for (std::size_t id = 0; id < mdc; ++id) {
                    anywnd.set(id, unit(rng) < 0.7F);
                }
                float fpm = unit(rng);
                std::vector<float> imatra = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                std::vector<float> genc0 = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                std::vector<float> plwnds = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                float fpm_ref = fpm;
                std::vector<float> imatra_ref = imatra;
                std::vector<float> genc0_ref = genc0;
                std::vector<float> plwnds_ref = plwnds;

                differential::store(m);
                swind0(m, io, sweep.idcmin.data(), sweep.idcmax.data(), isstop, grid.spcsig.data(),
                       thetaw, anywnd.port(), ufric, fpm, plwnds.data(), imatra.data(),
                       grid.spcdir.data(), genc0.data(), waves.kwave.data(), aiceloc);
                swind0_(sweep.idcmin.data(), sweep.idcmax.data(), &isstop, grid.spcsig.data(),
                        &thetaw, anywnd.ref(), &ufric, &fpm_ref, plwnds_ref.data(),
                        imatra_ref.data(), grid.spcdir.data(), genc0_ref.data(), waves.kwave.data(),
                        &aiceloc);
                const auto where = testing::Message() << "AGROW " << agrow << ", U10 " << u10
                                                      << ", ice " << ice << ", TESTFL " << testfl;
                EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << where;
                EXPECT_EQ(differential::mismatches<float>(genc0, genc0_ref), "") << where;
                EXPECT_EQ(differential::mismatches<float>(plwnds, plwnds_ref), "") << where;
                EXPECT_EQ(
                    differential::mismatches<float>(std::span(&fpm, 1), std::span(&fpm_ref, 1)), "")
                    << where;

                model::Modules after{};
                differential::load(after);
                EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                const auto [port_text, reference_text] = print.appended();
                EXPECT_EQ(port_text, reference_text) << where;
                printed += port_text.empty() ? 0 : 1;
            }
        }
    }
    EXPECT_GT(printed, 0);
}

}  // namespace
}  // namespace barracuda::swan
