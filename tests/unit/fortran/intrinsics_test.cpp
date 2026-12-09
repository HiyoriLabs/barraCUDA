// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/intrinsics.hpp"

#include <gtest/gtest.h>
#include <immintrin.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

namespace barracuda::fortran {
namespace {

// Zeros of both signs, infinities, NaNs of both signs and several payloads,
// signalling ones too, and ordinary values.
template <typename T, typename Bits>
std::vector<T> special_values() {
    using limits = std::numeric_limits<T>;
    constexpr int shift = limits::digits - 2;
    const Bits quiet = std::bit_cast<Bits>(limits::quiet_NaN());
    const Bits sign = Bits{1} << (sizeof(T) * 8 - 1);
    return {T{0},
            -T{0},
            T{1},
            T{-1},
            T{2},
            limits::denorm_min(),
            limits::max(),
            limits::infinity(),
            -limits::infinity(),
            limits::quiet_NaN(),
            std::bit_cast<T>(quiet | sign),
            std::bit_cast<T>(quiet | Bits{5}),
            std::bit_cast<T>((quiet | sign) | (Bits{1} << (shift - 1))),
            limits::signaling_NaN()};
}

// minss(x, y) and maxss(x, y) are the instructions with x in the destination,
// for every NaN payload and both signs of zero.
TEST(Minss, IsTheInstruction) {
    const auto floats = special_values<float, std::uint32_t>();
    for (const float x : floats) {
        for (const float y : floats) {
            const float min = _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(x), _mm_set_ss(y)));
            const float max = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(x), _mm_set_ss(y)));
            EXPECT_EQ(std::bit_cast<std::uint32_t>(minss(x, y)), std::bit_cast<std::uint32_t>(min))
                << x << ' ' << y;
            EXPECT_EQ(std::bit_cast<std::uint32_t>(maxss(x, y)), std::bit_cast<std::uint32_t>(max))
                << x << ' ' << y;
        }
    }
    const auto doubles = special_values<double, std::uint64_t>();
    for (const double x : doubles) {
        for (const double y : doubles) {
            const double min = _mm_cvtsd_f64(_mm_min_sd(_mm_set_sd(x), _mm_set_sd(y)));
            const double max = _mm_cvtsd_f64(_mm_max_sd(_mm_set_sd(x), _mm_set_sd(y)));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(minss(x, y)), std::bit_cast<std::uint64_t>(min))
                << x << ' ' << y;
            EXPECT_EQ(std::bit_cast<std::uint64_t>(maxss(x, y)), std::bit_cast<std::uint64_t>(max))
                << x << ' ' << y;
        }
    }
}

// Device code will call them, which needs them constexpr.
TEST(Minss, IsAConstantExpression) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    static_assert(minss(nan, 1.F) == 1.F && maxss(nan, 1.F) == 1.F);
    static_assert(minss(2., 1.) == 1. && maxss(1., 2.) == 2.);
}

TEST(Nint, RoundsHalfAwayFromZero) {
    EXPECT_EQ(nint(2.5F), 3);
    EXPECT_EQ(nint(-2.5F), -3);
    EXPECT_EQ(nint(0.49999997F), 0);
    EXPECT_EQ(nint(-0.5), -1);
}

TEST(Sign, TakesTheSignOfAZero) {
    EXPECT_EQ(sign(2.0F, -0.0F), -2.0F);
    EXPECT_EQ(sign(-2.0, 0.0), 2.0);
    EXPECT_EQ(sign(3, -1), -3);
    EXPECT_EQ(sign(-3, 0), 3);
}

TEST(Mod, KeepsTheSignOfTheDividend) {
    EXPECT_EQ(mod(-7, 3), -1);
    EXPECT_EQ(mod(-7.5F, 2.0F), -1.5F);
}

TEST(Powi, RaisesIntegersAsLibgfortranDoes) {
    EXPECT_EQ(powi(2, 10), 1024);
    EXPECT_EQ(powi(-3, 3), -27);
    EXPECT_EQ(powi(2, -1), 0);
    EXPECT_EQ(powi(-1, -3), -1);
    EXPECT_EQ(powi(1, -5), 1);
}

}  // namespace
}  // namespace barracuda::fortran
