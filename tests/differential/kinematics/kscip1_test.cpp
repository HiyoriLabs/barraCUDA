// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// KSCIP1 against the reference, across all three of its branches: deep
// water, the shallow limit and the approximate relation between them.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void kscip1_(const int* mmt, const float* sig, const float* d, float* k, float* cg,
                        float* n, float* nd);

namespace barracuda::swan {
namespace {

std::vector<float> log_uniform(std::mt19937& rng, int count, float lo, float hi) {
    std::uniform_real_distribution<float> exponent(lo, hi);
    std::vector<float> values;
    values.reserve(static_cast<std::size_t>(count) + 1);
    for (int i = 0; i < count; ++i) {
        values.push_back(math::pow(10.F, exponent(rng)));
    }
    return values;
}

TEST(Kscip1, MatchesReference) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::vector<float> sig = log_uniform(rng, 2000, -3.F, 1.5F);
    sig.push_back(1.E-7F);
    std::vector<float> depths = log_uniform(rng, 200, -2.F, 3.F);
    depths.push_back(0.01F);

    const int mmt = static_cast<int>(sig.size());
    const auto size = sig.size();
    for (const float d : depths) {
        std::vector<float> k(size), cg(size), n(size), nd(size);
        std::vector<float> k_ref(size), cg_ref(size), n_ref(size), nd_ref(size);
        kscip1(m, io, mmt, sig.data(), d, k.data(), cg.data(), n.data(), nd.data());
        kscip1_(&mmt, sig.data(), &d, k_ref.data(), cg_ref.data(), n_ref.data(), nd_ref.data());
        EXPECT_EQ(differential::mismatches<float>(k, k_ref), "") << "K at depth " << d;
        EXPECT_EQ(differential::mismatches<float>(cg, cg_ref), "") << "CG at depth " << d;
        EXPECT_EQ(differential::mismatches<float>(n, n_ref), "") << "N at depth " << d;
        EXPECT_EQ(differential::mismatches<float>(nd, nd_ref), "") << "ND at depth " << d;
    }
}

}  // namespace
}  // namespace barracuda::swan
