// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GAMMLN against the reference, for arguments from 1e-6 to 1e3, the
// half-integers SWTRCF passes, and negative arguments down to -4.4 where the
// formula still gives finite values.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "mathlib/math.hpp"
#include "service/gammln.hpp"
#include "support/compare.hpp"

extern "C" float gammln_(const float* xx);

namespace barracuda::swan {
namespace {

TEST(Gammln, MatchesReference) {
    std::mt19937 rng(5424);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> exponent(-6.F, 3.F);
    std::uniform_real_distribution<float> negative(-4.4F, 0.F);
    std::vector<float> xx;
    xx.reserve(3330);
    for (int i = 0; i < 3000; ++i) {
        xx.push_back(math::pow(10.F, exponent(rng)));
    }
    for (int i = 0; i < 300; ++i) {
        xx.push_back(negative(rng));
    }
    for (int i = 1; i <= 30; ++i) {
        xx.push_back(0.5F * static_cast<float>(i));
    }

    std::vector<float> port;
    std::vector<float> ref;
    for (const float x : xx) {
        port.push_back(gammln(x));
        ref.push_back(gammln_(&x));
    }
    EXPECT_EQ(differential::mismatches<float>(port, ref), "");
}

}  // namespace
}  // namespace barracuda::swan
