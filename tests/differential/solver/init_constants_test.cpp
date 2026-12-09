// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INIT_CONSTANTS against the reference: every M_CONSTANTS variable it sets,
// over a range of PI, GRAV, air and water densities and DEPMIN, and SQRT2,
// which it leaves alone.

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "mathlib/math.hpp"
#include "solver/init_constants.hpp"
#include "support/modules_bridge.hpp"

// gfortran's name for the module procedure.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __m_constants_MOD_init_constants();

namespace barracuda::swan {
namespace {

TEST(InitConstants, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (int trial = 0; trial < 200; ++trial) {
        model::Modules m{};
        auto& c3 = m.swcomm3;
        c3.pi = trial == 0 ? 4.F * math::atan(1.F) : 3.F + unit(rng);
        c3.grav = trial == 0 ? 9.81F : 9.7F + 0.2F * unit(rng);
        c3.pwind(16) = 1.F + 0.5F * unit(rng);
        c3.pwind(17) = 990.F + 50.F * unit(rng);
        c3.depmin = 0.001F + unit(rng);
        auto& k = m.m_constants;
        k.sqrt2 = unit(rng);
        k.nu = unit(rng);
        k.trshdep = -unit(rng);
        differential::store(m);

        init_constants(m);
        __m_constants_MOD_init_constants();

        model::Modules after{};
        differential::load(after);
        EXPECT_EQ(differential::differences(m, after), std::vector<std::string>{})
            << "trial " << trial;
    }
}

}  // namespace
}  // namespace barracuda::swan
