// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// src/fortran's powers and intrinsics against the same Fortran expressions
// compiled as the reference SWAN is (support/expressions.f90.in).

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "fortran/intrinsics.hpp"

extern "C" {
float ref_powi_float(float x, int n);
double ref_powi_double(double x, int n);
float ref_powi_float_variable(float x, int k);
double ref_powi_double_variable(double x, int k);
float ref_square_real_exponent(float x);
int ref_nint(float x);
int ref_floor(float a);
float ref_mod(float a, float p);
float ref_modulo(float a, float p);
int ref_modulo_int(int a, int p);
float ref_sign(float a, float b);
int ref_ceiling(float a);
}

namespace barracuda::fortran {
namespace {

// The special values, then random values of both signs, mostly where powers
// up to 64 stay finite.
template <typename T>
std::vector<T> samples() {
    using limits = std::numeric_limits<T>;
    std::vector<T> values = {T{0},
                             -T{0},
                             T{1},
                             T{-1},
                             T{0.5},
                             T{2},
                             T{3},
                             limits::min(),
                             limits::denorm_min(),
                             limits::max(),
                             limits::infinity(),
                             -limits::infinity(),
                             limits::quiet_NaN()};
    std::mt19937_64 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<T> mantissa(T{1}, T{2});
    std::uniform_int_distribution<int> narrow(-3, 1);
    std::uniform_int_distribution<int> wide(-limits::digits, limits::digits);
    for (int i = 0; i < 4000; ++i) {
        const T v = std::ldexp(mantissa(rng), i % 4 == 0 ? wide(rng) : narrow(rng));
        values.push_back(i % 2 == 0 ? v : -v);
    }
    return values;
}

template <typename T>
auto bits(T x) {
    if constexpr (sizeof(T) == sizeof(std::uint32_t)) {
        return std::bit_cast<std::uint32_t>(x);
    } else {
        return std::bit_cast<std::uint64_t>(x);
    }
}

template <int N>
void expect_constant_power_matches() {
    for (const float x : samples<float>()) {
        ASSERT_EQ(bits(powi<N>(x)), bits(ref_powi_float(x, N))) << "real x**" << N << ", x = " << x;
    }
    for (const double x : samples<double>()) {
        ASSERT_EQ(bits(powi<N>(x)), bits(ref_powi_double(x, N)))
            << "double x**" << N << ", x = " << x;
    }
}

template <int... I>
void expect_constant_powers_match(std::integer_sequence<int, I...> /*unused*/) {
    (expect_constant_power_matches<I - 16>(), ...);
}

TEST(Powi, ConstantExponentsRoundAsTheReference) {
    expect_constant_powers_match(std::make_integer_sequence<int, 81>{});
}

TEST(Powi, VariableExponentsRoundAsTheReference) {
    const auto floats = samples<float>();
    const auto doubles = samples<double>();
    for (int k = -20; k <= 70; ++k) {
        for (const float x : floats) {
            ASSERT_EQ(bits(powi(x, k)), bits(ref_powi_float_variable(x, k)))
                << "real x**k, k = " << k << ", x = " << x;
        }
        for (const double x : doubles) {
            ASSERT_EQ(bits(powi(x, k)), bits(ref_powi_double_variable(x, k)))
                << "double x**k, k = " << k << ", x = " << x;
        }
    }
}

// The reference build folds X**2. into X*X, so the port writes x * x.
TEST(Square, ARealExponentOfTwoIsAProduct) {
    for (const float x : samples<float>()) {
        ASSERT_EQ(bits(x * x), bits(ref_square_real_exponent(x))) << "x = " << x;
    }
}

TEST(Nint, RoundsAsTheReference) {
    std::vector<float> values = samples<float>();
    values.insert(values.end(), {0.5F, 1.5F, 2.5F, -0.5F, -1.5F, 0.49999997F, 8388609.0F});
    for (const float x : values) {
        if (std::isfinite(x) && std::fabs(x) < 1.0e9F) {
            ASSERT_EQ(nint(x), ref_nint(x)) << "x = " << x;
        }
    }
}

// Every value, NaN and those past int's range included.
TEST(Floor, RoundsDownAsTheReference) {
    std::vector<float> values = samples<float>();
    values.insert(values.end(), {-0.5F, -0.49999997F, -8388609.F, 2147483520.F, 2147483648.F,
                                 -2147483648.F, -2147483904.F, 1.E10F, -1.E10F});
    for (const float a : values) {
        ASSERT_EQ(floor(a), ref_floor(a)) << "a = " << a;
    }
}

TEST(Mod, MatchesTheReference) {
    const auto values = samples<float>();
    for (std::size_t i = 0; i + 1 < values.size(); ++i) {
        const float a = values[i];
        const float p = values[i + 1];
        ASSERT_EQ(bits(mod(a, p)), bits(ref_mod(a, p))) << "a = " << a << ", p = " << p;
    }
}

TEST(Modulo, MatchesTheReference) {
    const auto values = samples<float>();
    for (std::size_t i = 0; i + 1 < values.size(); ++i) {
        const float a = values[i];
        const float p = values[i + 1];
        ASSERT_EQ(bits(modulo(a, p)), bits(ref_modulo(a, p))) << "a = " << a << ", p = " << p;
    }
    for (const float a : {-6.F, -3.F, -0.F, 0.F, 3.F, 6.F, -0.5F, 2.5F}) {
        for (const float p : {3.F, -3.F}) {
            ASSERT_EQ(bits(modulo(a, p)), bits(ref_modulo(a, p))) << "a = " << a << ", p = " << p;
        }
    }
    for (int a = -25; a <= 25; ++a) {
        for (int p = -7; p <= 7; ++p) {
            if (p != 0) {
                ASSERT_EQ(modulo(a, p), ref_modulo_int(a, p)) << "a = " << a << ", p = " << p;
            }
        }
    }
}

TEST(Sign, MatchesTheReference) {
    const auto values = samples<float>();
    for (std::size_t i = 0; i + 1 < values.size(); ++i) {
        const float a = values[i];
        const float b = values[i + 1];
        ASSERT_EQ(bits(sign(a, b)), bits(ref_sign(a, b))) << "a = " << a << ", b = " << b;
    }
}

// Every value, NaN and those past int's range included.
TEST(Ceiling, RoundsUpAsTheReference) {
    std::vector<float> values = samples<float>();
    values.insert(values.end(), {-0.5F, 0.49999997F, 8388609.F, 2147483520.F, 2147483648.F,
                                 -2147483648.F, -2147483904.F, 1.E10F, -1.E10F});
    for (const float a : values) {
        ASSERT_EQ(ceiling(a), ref_ceiling(a)) << "a = " << a;
    }
}

}  // namespace
}  // namespace barracuda::fortran
