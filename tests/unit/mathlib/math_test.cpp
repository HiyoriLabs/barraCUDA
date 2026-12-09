// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// math.hpp's own functions, and the results that IEEE 754 and C's Annex F
// require of the correctly rounded ones at special arguments, which the
// differential tests' oracle cannot compute.

#include "mathlib/math.hpp"

#include <dlfcn.h>

#include <bit>
#include <climits>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace barracuda::math {
namespace {

constexpr float kInfF = std::numeric_limits<float>::infinity();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// libm.so.6's own function, which this program cannot call by name: it links
// the shim's C library names, as the reference does.
template <typename F>
F glibc(const char* name) {
    void* const libm = dlopen("libm.so.6", RTLD_NOW | RTLD_LOCAL);
    return libm == nullptr ? nullptr : reinterpret_cast<F>(dlsym(libm, name));
}

TEST(Lround, RoundsHalfwayCasesAwayFromZero) {
    EXPECT_EQ(lround(2.5F), 3);
    EXPECT_EQ(lround(-2.5F), -3);
    EXPECT_EQ(lround(0.49999997F), 0);
    EXPECT_EQ(lround(-0.5F), -1);
    EXPECT_EQ(lround(-0.49999999999999994), 0);
    EXPECT_EQ(lround(0x1.fffffffffffffp51), 0x10000000000000L);
}

TEST(Lround, GivesLongMinWhereLongCannotHoldTheResult) {
    for (const float x : {kNaNF, kInfF, -kInfF, 0x1p63F, 0x1p100F}) {
        EXPECT_EQ(lround(x), LONG_MIN) << x;
    }
    for (const double x : {kNaN, -kInf, 0x1p63, -0x1p1000}) {
        EXPECT_EQ(lround(x), LONG_MIN) << x;
    }
    EXPECT_EQ(lround(0x1.fffffep62F), 0x7fffff8000000000L);
    EXPECT_EQ(lround(-0x1.fffffffffffffp62), -0x7ffffffffffffc00L);
}

// The reference called the C library's lroundf and lround before the shim
// took their place, so the shim must give the same result on every input.
TEST(Lround, MatchesTheCLibrary) {
    const auto lroundf_c = glibc<long (*)(float)>("lroundf");
    const auto lround_c = glibc<long (*)(double)>("lround");
    ASSERT_NE(lroundf_c, nullptr);
    ASSERT_NE(lround_c, nullptr);
    std::vector<float> floats = {kNaNF, -kNaNF, kInfF, -kInfF, 0.F, -0.F, 0x1p63F, -0x1p63F};
    std::vector<double> doubles = {kNaN, -kNaN, kInf, -kInf, 0., -0., 0x1p63, -0x1p63};
    for (int k = -1000; k <= 1000; ++k) {
        const double half = k + 0.5;
        for (const double x : {half, std::nextafter(half, -kInf), std::nextafter(half, kInf)}) {
            doubles.push_back(x);
            floats.push_back(static_cast<float>(x));
        }
    }
    std::mt19937_64 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int i = 0; i < 100000; ++i) {
        const std::uint64_t random = rng();
        floats.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(random)));
        doubles.push_back(std::bit_cast<double>(random));
    }
    for (const float x : floats) {
        ASSERT_EQ(lround(x), lroundf_c(x)) << std::format("lroundf({:a})", x);
    }
    for (const double x : doubles) {
        ASSERT_EQ(lround(x), lround_c(x)) << std::format("lround({:a})", x);
    }
}

template <typename T>
void expect_identical(T got, T expected, const char* what) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(got)) << std::format("{} = {:a}, not a NaN", what, got);
    } else {
        EXPECT_EQ(std::bit_cast<Bits>(got), std::bit_cast<Bits>(expected))
            << std::format("{} = {:a}, not {:a}", what, got, expected);
    }
}

#define BARRACUDA_EXPECT(call, expected) expect_identical(call, expected, #call)

TEST(SpecialValues, FollowAnnexFInSinglePrecision) {
    BARRACUDA_EXPECT(sin(-0.F), -0.F);
    BARRACUDA_EXPECT(sin(kInfF), kNaNF);
    BARRACUDA_EXPECT(cos(-0.F), 1.F);
    BARRACUDA_EXPECT(cos(kNaNF), kNaNF);
    BARRACUDA_EXPECT(tan(-0.F), -0.F);
    BARRACUDA_EXPECT(asin(-0.F), -0.F);
    BARRACUDA_EXPECT(asin(1.5F), kNaNF);
    BARRACUDA_EXPECT(acos(1.F), 0.F);
    BARRACUDA_EXPECT(acos(-1.F), 0x1.921fb6p+1F);
    BARRACUDA_EXPECT(atan(-kInfF), -0x1.921fb6p+0F);
    BARRACUDA_EXPECT(atan2(-0.F, -0.F), -0x1.921fb6p+1F);
    BARRACUDA_EXPECT(atan2(0.F, 0.F), 0.F);
    BARRACUDA_EXPECT(atan2(1.F, -kInfF), 0x1.921fb6p+1F);
    BARRACUDA_EXPECT(sinh(-0.F), -0.F);
    BARRACUDA_EXPECT(sinh(-100.F), -kInfF);
    BARRACUDA_EXPECT(cosh(-kInfF), kInfF);
    BARRACUDA_EXPECT(tanh(-kInfF), -1.F);
    BARRACUDA_EXPECT(exp(-kInfF), 0.F);
    BARRACUDA_EXPECT(exp(100.F), kInfF);
    BARRACUDA_EXPECT(exp(-200.F), 0.F);
    BARRACUDA_EXPECT(log(1.F), 0.F);
    BARRACUDA_EXPECT(log(-0.F), -kInfF);
    BARRACUDA_EXPECT(log(-1.F), kNaNF);
    BARRACUDA_EXPECT(log10(1000.F), 3.F);
    BARRACUDA_EXPECT(log10(0.F), -kInfF);
    BARRACUDA_EXPECT(pow(kNaNF, 0.F), 1.F);
    BARRACUDA_EXPECT(pow(1.F, kNaNF), 1.F);
    BARRACUDA_EXPECT(pow(-1.F, kInfF), 1.F);
    BARRACUDA_EXPECT(pow(-0.F, -1.F), -kInfF);
    BARRACUDA_EXPECT(pow(-2.F, 3.F), -8.F);
    BARRACUDA_EXPECT(pow(-2.F, 0.5F), kNaNF);
    BARRACUDA_EXPECT(sqrt(-0.F), -0.F);
}

TEST(SpecialValues, FollowAnnexFInDoublePrecision) {
    BARRACUDA_EXPECT(sin(-0.), -0.);
    BARRACUDA_EXPECT(sin(-kInf), kNaN);
    BARRACUDA_EXPECT(cos(-0.), 1.);
    BARRACUDA_EXPECT(log(1.), 0.);
    BARRACUDA_EXPECT(log(0.), -kInf);
    BARRACUDA_EXPECT(log(-0x1p-1074), kNaN);
    BARRACUDA_EXPECT(pow(kNaN, -0.), 1.);
    BARRACUDA_EXPECT(pow(-3., 3.), -27.);
    BARRACUDA_EXPECT(pow(0x1p-600, 2.), 0.);
    BARRACUDA_EXPECT(pow(10., 400.), kInf);
    BARRACUDA_EXPECT(atan2(0., -0.), 0x1.921fb54442d18p+1);
    BARRACUDA_EXPECT(atan2(-1., 0.), -0x1.921fb54442d18p+0);
    BARRACUDA_EXPECT(hypot(kInf, kNaN), kInf);
    BARRACUDA_EXPECT(hypot(kNaN, -kInf), kInf);
    BARRACUDA_EXPECT(hypot(3., -4.), 5.);
    BARRACUDA_EXPECT(sqrt(2.), 0x1.6a09e667f3bcdp+0);
}

#undef BARRACUDA_EXPECT

}  // namespace
}  // namespace barracuda::math
