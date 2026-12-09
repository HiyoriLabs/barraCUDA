// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NG against the reference, over plausible mud layers: thin to thick
// against the boundary layer, light to dense and slightly to very viscous mud,
// in shallow to intermediate water.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/ng.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void ng_(const float* sigma, const float* h_wdepth, const float* dtilde,
                    const float* zeta, const float* sbltm, const float* gamma, const float* wk,
                    float* wkdr, float* diss);

namespace barracuda::swan {
namespace {

TEST(Ng, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto log_uniform = [&](float lo, float hi) {
        return math::pow(10.F, lo + (hi - lo) * unit(rng));
    };

    const float kinvisw = 1.3E-6F;
    std::vector<float> wkdr, diss, wkdr_ref, diss_ref;
    for (int sample = 0; sample < 20000; ++sample) {
        const float sigma = log_uniform(-0.7F, 0.8F);
        const float h = log_uniform(-2.F, 2.F);
        const float wk = log_uniform(-3.F, 1.F) / h;
        const float rhom = 1100.F + 600.F * unit(rng);
        const float gamma = 1025.F / rhom;
        const float kinvism = log_uniform(-5.F, -1.F);
        const float zeta = math::sqrt(kinvism / kinvisw);
        const float sbltm = math::sqrt((2.F * kinvism) / sigma);
        const float dtilde = log_uniform(-2.F, 1.6F);
        float port_wkdr = 0.F;
        float port_diss = 0.F;
        float ref_wkdr = 0.F;
        float ref_diss = 0.F;
        ng(m, io, sigma, h, dtilde, zeta, sbltm, gamma, wk, port_wkdr, port_diss);
        ng_(&sigma, &h, &dtilde, &zeta, &sbltm, &gamma, &wk, &ref_wkdr, &ref_diss);
        wkdr.push_back(port_wkdr);
        diss.push_back(port_diss);
        wkdr_ref.push_back(ref_wkdr);
        diss_ref.push_back(ref_diss);
    }
    EXPECT_EQ(differential::mismatches<float>(wkdr, wkdr_ref), "") << "WKDR";
    EXPECT_EQ(differential::mismatches<float>(diss, diss_ref), "") << "DISS";

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
