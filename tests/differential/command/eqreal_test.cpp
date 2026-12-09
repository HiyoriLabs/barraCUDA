// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EQREAL against the reference, on equal, nearly equal and distinct pairs,
// signed zeros, subnormals, infinities and NaN.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/io.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" int eqreal_(const float* real1, const float* real2);

namespace barracuda::swan {
namespace {

TEST(Eqreal, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float tiny = std::numeric_limits<float>::min();
    constexpr float sub = std::numeric_limits<float>::denorm_min();
    std::vector<std::pair<float, float>> pairs = {
        {0.F, 0.F},        {0.F, -0.F},        {1.F, 1.F},          {-9.F, -9.F},
        {1.F, 1.0000001F}, {1.E-20F, 1.E-20F}, {1.E-20F, 1.1E-20F}, {tiny, 0.F},
        {tiny, -tiny},     {2.F * tiny, 0.F},  {sub, 0.F},          {sub, -sub},
        {tiny + sub, sub}, {inf, inf},         {inf, -inf},         {inf, 1.F},
        {-inf, 0.F},       {nan, nan},         {nan, 1.F},          {1.F, nan},
        {-99.F, -99.F},    {-99.F, -98.99F},   {3.4E38F, -3.4E38F},
    };

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> value(-10.F, 10.F);
    std::uniform_int_distribution<int> ulps(-3, 3);
    for (int i = 0; i < 2000; ++i) {
        const float a = value(rng);
        float b = a;
        for (int k = ulps(rng); k != 0; k += (k > 0 ? -1 : 1)) {
            b = std::nextafter(b, k > 0 ? inf : -inf);
        }
        pairs.emplace_back(a, b);
        pairs.emplace_back(a, value(rng));
    }

    std::vector<int> port;
    std::vector<int> ref;
    for (const auto& [a, b] : pairs) {
        port.push_back(eqreal(m, io, a, b) ? 1 : 0);
        ref.push_back(eqreal_(&a, &b) != 0 ? 1 : 0);
    }
    EXPECT_EQ(differential::mismatches<int>(port, ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
