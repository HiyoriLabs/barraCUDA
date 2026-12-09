// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND0_NRL against the reference: winds from calm to 40 m/s from random
// directions on a grid up to 2 Hz (so method 1 reduces the input above
// 1 Hz), linear growth coefficients from 1e-7 to 1e-2 (so method 2 limits
// the stress in some cases and not in others), depths from 0.5 to 1000 m and
// random wind masks; and the test output of TESTFL at ITEST 130 at 15 m/s.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "fortran/io.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swind0_nrl.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

// gfortran's name for the module procedure.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __sdsbabanin_MOD_swind0_nrl(const float* spcsig, const float* thetaw,
                                            const int* anywnd, const float* ufric, float* fpm,
                                            float* memsina, const float* spcdir,
                                            const float* kwave);

namespace barracuda::swan {
namespace {

TEST(Swind0Nrl, MatchesReference) {
    model::Modules m{};
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(45, "swind0_nrl_test", "matches");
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

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto mdc = static_cast<std::size_t>(grid.mdc);
    const auto msc = static_cast<std::size_t>(grid.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);

    for (const float depth : {0.5F, 5.F, 50.F, 1000.F}) {
        const std::vector<float> depths(model::Swcomm3::micmax, depth);
        const test::Dispersion waves = test::dispersion(m, io, grid, depths);
        // A NaN growth coefficient makes the input NaN, which its MAX(0.,...)
        // drops.
        for (const float agrow : {0.0015F, 1.E-7F, 1.E-5F, 1.E-2F, differential::kNaN}) {
            c3.pwind(31) = agrow;
            for (const float u10 : {0.F, 2.F, 8.F, 15.F, 25.F, 40.F}) {
                for (int sample = 0; sample < 3; ++sample) {
                    m.swcomm4.testfl = sample == 1 && u10 == 15.F;
                    m.ocpcomm4.itest = m.swcomm4.testfl ? 130 : 0;
                    const float thetaw = c3.pi2 * unit(rng);
                    const float ufric = test::friction_velocity(u10);
                    test::Logicals anywnd(mdc);
                    for (std::size_t id = 0; id < mdc; ++id) {
                        anywnd.set(id, sample == 0 || unit(rng) < 0.7F);
                    }
                    float fpm = unit(rng);
                    std::vector<float> memsina =
                        test::uniform(rng, mdc * msc * mcgrd, -1.E-3F, 1.E-3F);
                    float fpm_ref = fpm;
                    std::vector<float> memsina_ref = memsina;

                    differential::store(m);
                    swind0_nrl(m, io, grid.spcsig.data(), thetaw, anywnd.port(), ufric, fpm,
                               memsina.data(), grid.spcdir.data(), waves.kwave.data());
                    __sdsbabanin_MOD_swind0_nrl(grid.spcsig.data(), &thetaw, anywnd.ref(), &ufric,
                                                &fpm_ref, memsina_ref.data(), grid.spcdir.data(),
                                                waves.kwave.data());
                    const auto where = testing::Message() << "depth " << depth << ", AGROW "
                                                          << agrow << ", U10 " << u10;
                    EXPECT_EQ(differential::mismatches<float>(memsina, memsina_ref), "") << where;
                    EXPECT_EQ(
                        differential::mismatches<float>(std::span(&fpm, 1), std::span(&fpm_ref, 1)),
                        "")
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
    }
    EXPECT_GT(printed, 0);
}

}  // namespace
}  // namespace barracuda::swan
