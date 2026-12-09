// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SURF_ROUGH_FAN against the reference: wind speeds from calm to 40 m/s,
// on both sides of and at the 12.5 m/s switch; peak-input frequencies of
// 1 Hz (the only value SWAN sets) and 0.05-1 Hz; and incoming friction
// velocities of zero and above.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "physics/surf_rough_fan.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"

// gfortran's name for the module procedure.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __sdsbabanin_MOD_surf_rough_fan(const float* fpi, const float* u, float* ust,
                                                float* cd);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

TEST(SurfRoughFan, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const int samples = 5000;
    std::vector<float> ust;
    std::vector<float> ust_ref;
    std::vector<float> cd;
    std::vector<float> cd_ref;
    ust.reserve(samples);
    ust_ref.reserve(samples);
    cd.reserve(samples);
    cd_ref.reserve(samples);
    for (int sample = 0; sample < samples; ++sample) {
        float u = 0.F;
        if (sample % 50 == 1) {
            u = -uniform(rng, 0.F, 1.F);
        } else if (sample % 50 == 2) {
            u = 12.5F;
        } else if (sample % 50 != 0) {
            u = sample % 2 == 0 ? uniform(rng, 0.F, 12.5F) : uniform(rng, 0.F, 40.F);
        }
        const float fpi = sample % 3 == 0 ? 1.F : log_uniform(rng, 0.05F, 1.F);
        const float ust_in = sample % 4 == 0 ? 0.F : uniform(rng, 0.F, 2.F);

        float port_ust = ust_in;
        float port_cd = -1.F;
        float reference_ust = ust_in;
        float reference_cd = -1.F;
        surf_rough_fan(fpi, u, port_ust, port_cd);
        __sdsbabanin_MOD_surf_rough_fan(&fpi, &u, &reference_ust, &reference_cd);
        ust.push_back(port_ust);
        ust_ref.push_back(reference_ust);
        cd.push_back(port_cd);
        cd_ref.push_back(reference_cd);
    }
    EXPECT_EQ(differential::mismatches<float>(ust, ust_ref), "");
    EXPECT_EQ(differential::mismatches<float>(cd, cd_ref), "");
}

}  // namespace
}  // namespace barracuda::swan
