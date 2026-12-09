// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Checks math.hpp's binary64 functions on the device against the host, at
// special values, at 2^28 random inputs each and at CORE-MATH's worst cases.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/mathlib/device_matches_host.cuh"
#include "gpu/mathlib/worst_cases.hpp"
#include "mathlib/math.hpp"

namespace barracuda::math::testing {
namespace {

struct Atan2 {
    static constexpr const char* name = "atan2";
    __host__ __device__ double operator()(double y, double x) const { return math::atan2(y, x); }
};
struct Cos {
    static constexpr const char* name = "cos";
    __host__ __device__ double operator()(double x) const { return math::cos(x); }
};
struct Hypot {
    static constexpr const char* name = "hypot";
    __host__ __device__ double operator()(double x, double y) const { return math::hypot(x, y); }
};
struct Log {
    static constexpr const char* name = "log";
    __host__ __device__ double operator()(double x) const { return math::log(x); }
};
struct Pow {
    static constexpr const char* name = "pow";
    __host__ __device__ double operator()(double x, double y) const { return math::pow(x, y); }
};
struct Sin {
    static constexpr const char* name = "sin";
    __host__ __device__ double operator()(double x) const { return math::sin(x); }
};
struct Sqrt {
    static constexpr const char* name = "sqrt";
    __host__ __device__ double operator()(double x) const { return math::sqrt(x); }
};
struct Lround {
    static constexpr const char* name = "lround";
    __host__ __device__ long operator()(double x) const { return math::lround(x); }
};

constexpr double infinity = std::numeric_limits<double>::infinity();

// Zeros, infinities, NaNs and the largest double, and each power of two with
// its neighbours, which are the edges of every binade from the subnormals
// up, all of both signs.
std::vector<double> special_doubles() {
    std::vector<double> values{
        std::numeric_limits<double>::max(), infinity, from_bits<double>(0x7ff8000000000000),
        from_bits<double>(0x7ff0000000000001), from_bits<double>(0x7ff5a5a5a5a5a5a5)};
    for (int e = -1074; e <= 1023; ++e) {
        const double p = std::ldexp(1.0, e);
        values.insert(values.end(), {p, std::nextafter(p, 0.0), std::nextafter(p, infinity)});
    }
    const std::size_t positive = values.size();
    for (std::size_t k = 0; k < positive; ++k)
        values.push_back(-values[k]);
    return values;
}

// The arguments that atan2, hypot and pow treat apart, of both signs.
std::vector<double> key_doubles() {
    std::vector<double> values{0.0,
                               1.0,
                               2.0,
                               0.5,
                               1.5,
                               3.0,
                               10.0,
                               1.0 / 3,
                               std::nextafter(1.0, 0.0),
                               std::nextafter(1.0, 2.0),
                               0x1p52,
                               0x1p53,
                               0x1p53 + 2,
                               0x1p63,
                               std::numeric_limits<double>::denorm_min(),
                               std::numeric_limits<double>::min(),
                               std::numeric_limits<double>::max(),
                               infinity,
                               from_bits<double>(0x7ff8000000000000),
                               from_bits<double>(0x7ff0000000000001)};
    const std::size_t positive = values.size();
    for (std::size_t k = 0; k < positive; ++k)
        values.push_back(-values[k]);
    return values;
}

// Each special double with each key double, both ways round.
std::vector<Pair<double>> special_pairs() {
    std::vector<Pair<double>> p;
    for (const double s : special_doubles()) {
        for (const double k : key_doubles()) {
            p.push_back({s, k});
            p.push_back({k, s});
        }
    }
    return p;
}

// The values that lround rounds to nearest, ties away from zero: each
// integer and half-integer up to 1024, the halves on either side of each
// power of two up to 2^52, where halves stop being doubles, and their
// neighbours, of both signs.
std::vector<double> halfway_doubles() {
    std::vector<double> values;
    for (int k = 0; k <= 2048; ++k)
        values.push_back(k / 2.0);
    for (int e = 1; e <= 52; ++e) {
        const double p = std::ldexp(1.0, e);
        values.insert(values.end(), {p - 0.5, p + 0.5});
    }
    const std::size_t exact = values.size();
    for (std::size_t k = 0; k < exact; ++k) {
        values.insert(values.end(),
                      {std::nextafter(values[k], 0.0), std::nextafter(values[k], infinity)});
    }
    const std::size_t positive = values.size();
    for (std::size_t k = 0; k < positive; ++k)
        values.push_back(-values[k]);
    return values;
}

TEST(Binary64, CosAtSpecialValues) {
    expect_device_matches_host_at<Cos>(special_doubles());
}
TEST(Binary64, LogAtSpecialValues) {
    expect_device_matches_host_at<Log>(special_doubles());
}
TEST(Binary64, SinAtSpecialValues) {
    expect_device_matches_host_at<Sin>(special_doubles());
}
TEST(Binary64, SqrtAtSpecialValues) {
    expect_device_matches_host_at<Sqrt>(special_doubles());
}
TEST(Binary64, LroundAtSpecialAndHalfwayValues) {
    std::vector<double> values = special_doubles();
    const std::vector<double> halfway = halfway_doubles();
    values.insert(values.end(), halfway.begin(), halfway.end());
    expect_device_matches_host_at<Lround>(std::move(values));
}
TEST(Binary64, Atan2AtSpecialPairs) {
    expect_device_matches_host_at<Atan2>(special_pairs());
}
TEST(Binary64, HypotAtSpecialPairs) {
    expect_device_matches_host_at<Hypot>(special_pairs());
}
TEST(Binary64, PowAtSpecialPairs) {
    expect_device_matches_host_at<Pow>(special_pairs());
}

TEST(Binary64, Atan2AtWorstCases) {
    expect_device_matches_host_at<Atan2>(pairs(atan2_worst_cases));
}
TEST(Binary64, CosAtWorstCases) {
    expect_device_matches_host_at<Cos>(
        std::vector<double>(std::begin(cos_worst_cases), std::end(cos_worst_cases)));
}
TEST(Binary64, HypotAtWorstCases) {
    expect_device_matches_host_at<Hypot>(pairs(hypot_worst_cases));
}
TEST(Binary64, LogAtWorstCases) {
    expect_device_matches_host_at<Log>(
        std::vector<double>(std::begin(log_worst_cases), std::end(log_worst_cases)));
}
TEST(Binary64, PowAtWorstCases) {
    expect_device_matches_host_at<Pow>(pairs(pow_worst_cases));
}
TEST(Binary64, SinAtWorstCases) {
    expect_device_matches_host_at<Sin>(
        std::vector<double>(std::begin(sin_worst_cases), std::end(sin_worst_cases)));
}

// A double of the random bits r with a magnitude from 2^low to 2^(high + 1),
// of either sign.
__host__ __device__ double scaled(std::uint64_t r, int low, int high) {
    const auto exponent = static_cast<std::uint64_t>(
        static_cast<int>(r >> 52 & 0x7ff) % (high - low + 1) + low + 1023);
    return from_bits<double>((r & 0x800fffffffffffffULL) | exponent << 52);
}

// Random inputs for each function: a quarter of them any doubles, and the
// rest from the ranges where the function does most of its work.
struct ForCosAndSin {
    // Tiny arguments, arguments that need no long reduction, and large ones.
    __host__ __device__ double operator()(std::uint64_t i) const {
        const std::uint64_t r = random_bits(i);
        return (r & 3) == 0 ? from_bits<double>(random_bits(~i)) : scaled(random_bits(~i), -30, 40);
    }
};
struct ForLog {
    // Positive arguments, and arguments near 1, where log is near 0.
    __host__ __device__ double operator()(std::uint64_t i) const {
        const std::uint64_t r = random_bits(i);
        const std::uint64_t s = random_bits(~i);
        switch (r & 3) {
            case 0:
                return from_bits<double>(s);
            case 1:
                return 1.0 + scaled(s, -60, -1);
            default:
                return std::fabs(scaled(s, -1022, 1023));
        }
    }
};
struct ForSqrtAndLround {
    // Arguments below 2^63, which lround rounds rather than reports.
    __host__ __device__ double operator()(std::uint64_t i) const {
        const std::uint64_t r = random_bits(i);
        return (r & 3) == 0 ? from_bits<double>(random_bits(~i)) : scaled(random_bits(~i), -2, 62);
    }
};
struct ForAtan2AndHypot {
    // Arguments up to 2^80 apart in magnitude.
    __host__ __device__ Pair<double> operator()(std::uint64_t i) const {
        const std::uint64_t r = random_bits(i);
        const std::uint64_t s = random_bits(~i);
        const std::uint64_t t = random_bits(i ^ 0x5555555555555555ULL);
        if ((r & 3) == 0) return {from_bits<double>(s), from_bits<double>(t)};
        return {scaled(s, -40, 40), scaled(t, -40, 40)};
    }
};
struct ForPow {
    // Positive bases with exponents that keep most powers finite and
    // nonzero, and bases near 1 with large exponents.
    __host__ __device__ Pair<double> operator()(std::uint64_t i) const {
        const std::uint64_t r = random_bits(i);
        const std::uint64_t s = random_bits(~i);
        const std::uint64_t t = random_bits(i ^ 0x5555555555555555ULL);
        switch (r & 3) {
            case 0:
                return {from_bits<double>(s), from_bits<double>(t)};
            case 1:
                return {1.0 + scaled(s, -55, -1), scaled(t, 0, 50)};
            default:
                return {std::fabs(scaled(s, -8, 7)), scaled(t, -10, 9)};
        }
    }
};

// Each test takes a quarter of the 2^28 inputs.
constexpr std::uint64_t random_quarter = std::uint64_t{1} << 26;

class RandomInputs : public ::testing::TestWithParam<std::uint64_t> {
protected:
    template <typename F, typename Generate>
    void check() const {
        expect_device_matches_host(AtGenerated<F, Generate>{}, GetParam() * random_quarter,
                                   random_quarter);
    }
};

TEST_P(RandomInputs, Atan2) {
    check<Atan2, ForAtan2AndHypot>();
}
TEST_P(RandomInputs, Cos) {
    check<Cos, ForCosAndSin>();
}
TEST_P(RandomInputs, Hypot) {
    check<Hypot, ForAtan2AndHypot>();
}
TEST_P(RandomInputs, Log) {
    check<Log, ForLog>();
}
TEST_P(RandomInputs, Pow) {
    check<Pow, ForPow>();
}
TEST_P(RandomInputs, Sin) {
    check<Sin, ForCosAndSin>();
}
TEST_P(RandomInputs, Sqrt) {
    check<Sqrt, ForSqrtAndLround>();
}
TEST_P(RandomInputs, Lround) {
    check<Lround, ForSqrtAndLround>();
}

INSTANTIATE_TEST_SUITE_P(Quarter, RandomInputs, ::testing::Range<std::uint64_t>(0, 4));

}  // namespace
}  // namespace barracuda::math::testing
