// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GAMMAF against the reference: the Gamma function of the arguments SWTRCF
// passes for the FIG source, and arguments small or large enough for the
// logarithm to be clipped at 30. The clip at -30 cannot be reached, since
// GAMMLN stays above -0.13 for positive arguments.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "service/gammaf.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" float gammaf_(const float* xx);

namespace barracuda::swan {
namespace {

TEST(Gammaf, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(5399);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> ms(0.F, 12.F);
    std::uniform_real_distribution<float> exponent(-15.F, 2.5F);
    std::vector<float> xx;
    for (int i = 0; i < 1000; ++i) {
        const float s = ms(rng);
        xx.push_back(0.5F * s + 1.F);
        xx.push_back(0.5F * s + 0.5F);
    }
    for (int i = 0; i < 1000; ++i) {
        xx.push_back(math::pow(10.F, exponent(rng)));
    }

    std::vector<float> port;
    std::vector<float> ref;
    int clipped = 0;
    for (const float x : xx) {
        port.push_back(gammaf(m, io, x));
        ref.push_back(gammaf_(&x));
        if (port.back() == math::exp(30.F)) {
            ++clipped;
        }
    }
    EXPECT_EQ(differential::mismatches<float>(port, ref), "");
    EXPECT_GT(clipped, 0);

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
