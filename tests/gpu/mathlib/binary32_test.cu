// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Checks math.hpp's binary32 functions on the device against the host. The
// functions of one float are tried at every float. atan2f and powf have 2^64
// argument pairs, too many to try, so they are tried at every float as each
// argument with a random other one, at every pair of special values, and at
// CORE-MATH's worst cases.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "gpu/mathlib/device_matches_host.cuh"
#include "gpu/mathlib/worst_cases.hpp"
#include "mathlib/math.hpp"

namespace barracuda::math::testing {
namespace {

struct Acosf {
    static constexpr const char* name = "acosf";
    __host__ __device__ float operator()(float x) const { return math::acos(x); }
};
struct Asinf {
    static constexpr const char* name = "asinf";
    __host__ __device__ float operator()(float x) const { return math::asin(x); }
};
struct Atanf {
    static constexpr const char* name = "atanf";
    __host__ __device__ float operator()(float x) const { return math::atan(x); }
};
struct Atan2f {
    static constexpr const char* name = "atan2f";
    __host__ __device__ float operator()(float y, float x) const { return math::atan2(y, x); }
};
struct Cosf {
    static constexpr const char* name = "cosf";
    __host__ __device__ float operator()(float x) const { return math::cos(x); }
};
struct Coshf {
    static constexpr const char* name = "coshf";
    __host__ __device__ float operator()(float x) const { return math::cosh(x); }
};
struct Expf {
    static constexpr const char* name = "expf";
    __host__ __device__ float operator()(float x) const { return math::exp(x); }
};
struct Logf {
    static constexpr const char* name = "logf";
    __host__ __device__ float operator()(float x) const { return math::log(x); }
};
struct Log10f {
    static constexpr const char* name = "log10f";
    __host__ __device__ float operator()(float x) const { return math::log10(x); }
};
struct Powf {
    static constexpr const char* name = "powf";
    __host__ __device__ float operator()(float x, float y) const { return math::pow(x, y); }
};
struct Sinf {
    static constexpr const char* name = "sinf";
    __host__ __device__ float operator()(float x) const { return math::sin(x); }
};
struct Sinhf {
    static constexpr const char* name = "sinhf";
    __host__ __device__ float operator()(float x) const { return math::sinh(x); }
};
struct Tanf {
    static constexpr const char* name = "tanf";
    __host__ __device__ float operator()(float x) const { return math::tan(x); }
};
struct Tanhf {
    static constexpr const char* name = "tanhf";
    __host__ __device__ float operator()(float x) const { return math::tanh(x); }
};
struct Sqrtf {
    static constexpr const char* name = "sqrtf";
    __host__ __device__ float operator()(float x) const { return math::sqrt(x); }
};
struct Lroundf {
    static constexpr const char* name = "lroundf";
    __host__ __device__ long operator()(float x) const { return math::lround(x); }
};

// The float with the bits i.
struct FloatWithBits {
    __host__ __device__ float operator()(std::uint64_t i) const {
        return from_bits<float>(static_cast<std::uint32_t>(i));
    }
};

// Each test takes a quarter of the 2^32 floats, so that ctest can share the
// host's part of the work among the CPUs.
constexpr std::uint64_t quarter = std::uint64_t{1} << 30;

class EveryFloat : public ::testing::TestWithParam<std::uint64_t> {
protected:
    template <typename F>
    void check() const {
        expect_device_matches_host(AtGenerated<F, FloatWithBits>{}, GetParam() * quarter, quarter);
    }
};

TEST_P(EveryFloat, Acosf) {
    check<Acosf>();
}
TEST_P(EveryFloat, Asinf) {
    check<Asinf>();
}
TEST_P(EveryFloat, Atanf) {
    check<Atanf>();
}
TEST_P(EveryFloat, Cosf) {
    check<Cosf>();
}
TEST_P(EveryFloat, Coshf) {
    check<Coshf>();
}
TEST_P(EveryFloat, Expf) {
    check<Expf>();
}
TEST_P(EveryFloat, Logf) {
    check<Logf>();
}
TEST_P(EveryFloat, Log10f) {
    check<Log10f>();
}
TEST_P(EveryFloat, Sinf) {
    check<Sinf>();
}
TEST_P(EveryFloat, Sinhf) {
    check<Sinhf>();
}
TEST_P(EveryFloat, Tanf) {
    check<Tanf>();
}
TEST_P(EveryFloat, Tanhf) {
    check<Tanhf>();
}
TEST_P(EveryFloat, Sqrtf) {
    check<Sqrtf>();
}
TEST_P(EveryFloat, Lroundf) {
    check<Lroundf>();
}

INSTANTIATE_TEST_SUITE_P(Quarter, EveryFloat, ::testing::Range<std::uint64_t>(0, 4));

// Any float.
struct AnyFloat {
    __host__ __device__ float operator()(std::uint64_t r) const {
        return from_bits<float>(static_cast<std::uint32_t>(r));
    }
};

// A float of either sign from 2^-10 to 2^10 in magnitude, which as a base or
// an exponent of powf keeps most powers finite and nonzero.
struct ModerateFloat {
    __host__ __device__ float operator()(std::uint64_t r) const {
        const auto sign = static_cast<std::uint32_t>(r >> 63);
        const auto exponent = static_cast<std::uint32_t>((r >> 32) % 20 + 127 - 10);
        const auto fraction = static_cast<std::uint32_t>(r & 0x7fffff);
        return from_bits<float>(sign << 31 | exponent << 23 | fraction);
    }
};

// The float with the bits i as argument number every (0 or 1), and an Other
// from random bits as the other argument.
template <int every, typename Other>
struct EveryFloatAndOther {
    __host__ __device__ Pair<float> operator()(std::uint64_t i) const {
        const float x = from_bits<float>(static_cast<std::uint32_t>(i));
        const float other = Other{}(random_bits(i));
        return every == 0 ? Pair<float>{x, other} : Pair<float>{other, x};
    }
};

class EveryFloatWithAnother : public ::testing::TestWithParam<std::uint64_t> {
protected:
    template <typename F, typename Generate>
    void check() const {
        expect_device_matches_host(AtGenerated<F, Generate>{}, GetParam() * quarter, quarter);
    }
};

TEST_P(EveryFloatWithAnother, Atan2fOfEveryY) {
    check<Atan2f, EveryFloatAndOther<0, AnyFloat>>();
}
TEST_P(EveryFloatWithAnother, Atan2fOfEveryX) {
    check<Atan2f, EveryFloatAndOther<1, AnyFloat>>();
}
TEST_P(EveryFloatWithAnother, PowfOfEveryBase) {
    check<Powf, EveryFloatAndOther<0, ModerateFloat>>();
}
TEST_P(EveryFloatWithAnother, PowfOfEveryExponent) {
    check<Powf, EveryFloatAndOther<1, ModerateFloat>>();
}

INSTANTIATE_TEST_SUITE_P(Quarter, EveryFloatWithAnother, ::testing::Range<std::uint64_t>(0, 4));

// Zeros, infinities, NaNs and the largest float, each power of two with its
// neighbours, which are the edges of every binade from the subnormals up, and
// the small integers and halves that powf treats apart, all of both signs.
std::vector<float> special_floats() {
    constexpr float infinity = std::numeric_limits<float>::infinity();
    std::vector<float> values{std::numeric_limits<float>::max(), infinity,
                              from_bits<float>(0x7fc00000), from_bits<float>(0x7f800001),
                              from_bits<float>(0x7fa5a5a5)};
    for (int e = -149; e <= 127; ++e) {
        const float p = std::ldexp(1.0F, e);
        values.insert(values.end(), {p, std::nextafter(p, 0.0F), std::nextafter(p, infinity)});
    }
    for (const float v : {1.5F, 2.5F, 3.0F, 5.0F, 7.0F, 10.0F, 0.1F, 1.0F / 3}) {
        values.push_back(v);
    }
    const std::size_t positive = values.size();
    for (std::size_t k = 0; k < positive; ++k)
        values.push_back(-values[k]);
    return values;
}

std::vector<Pair<float>> all_pairs(const std::vector<float>& values) {
    std::vector<Pair<float>> p;
    for (const float a : values) {
        for (const float b : values)
            p.push_back({a, b});
    }
    return p;
}

TEST(Binary32, Atan2fAtSpecialPairs) {
    expect_device_matches_host_at<Atan2f>(all_pairs(special_floats()));
}

TEST(Binary32, PowfAtSpecialPairs) {
    expect_device_matches_host_at<Powf>(all_pairs(special_floats()));
}

TEST(Binary32, Atan2fAtWorstCases) {
    expect_device_matches_host_at<Atan2f>(pairs(atan2f_worst_cases));
}

TEST(Binary32, PowfAtWorstCases) {
    expect_device_matches_host_at<Powf>(pairs(powf_worst_cases));
}

}  // namespace
}  // namespace barracuda::math::testing
