// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The math shim must round every result correctly. oracle.f90 holds sampled
// and hard inputs for each function, with the correctly rounded results that
// gfortran computed at compile time with MPFR. Each function is checked as
// the port calls it, through math.hpp, and as the reference calls it, through
// the C library's names that libm.cpp serves. Correct rounding is what makes
// the two agree with each other, and later with the device.

#include <bit>
#include <cstdint>
#include <format>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

// The oracle's arrays and the ref_ functions, from oracle.f90.
#define BARRACUDA_ORACLE_1(T, f)     \
    extern const int oracle_##f##_n; \
    extern const T oracle_##f##_x[]; \
    extern const T oracle_##f##_r[]; \
    T ref_##f(T x);
#define BARRACUDA_ORACLE_2(T, f, a, b) \
    extern const int oracle_##f##_n;   \
    extern const T oracle_##f##_##a[]; \
    extern const T oracle_##f##_##b[]; \
    extern const T oracle_##f##_r[];

extern "C" {
BARRACUDA_ORACLE_1(float, acosf)
BARRACUDA_ORACLE_1(float, asinf)
BARRACUDA_ORACLE_1(float, atanf)
BARRACUDA_ORACLE_1(float, cosf)
BARRACUDA_ORACLE_1(float, coshf)
BARRACUDA_ORACLE_1(float, expf)
BARRACUDA_ORACLE_1(float, logf)
BARRACUDA_ORACLE_1(float, log10f)
BARRACUDA_ORACLE_1(float, sinf)
BARRACUDA_ORACLE_1(float, sinhf)
BARRACUDA_ORACLE_1(float, tanf)
BARRACUDA_ORACLE_1(float, tanhf)
BARRACUDA_ORACLE_1(double, cos)
BARRACUDA_ORACLE_1(double, log)
BARRACUDA_ORACLE_1(double, sin)
BARRACUDA_ORACLE_2(float, atan2f, y, x)
BARRACUDA_ORACLE_2(float, powf, x, y)
BARRACUDA_ORACLE_2(double, atan2, y, x)
BARRACUDA_ORACLE_2(double, pow, x, y)
BARRACUDA_ORACLE_2(double, hypot, x, y)
float ref_atan2f(float y, float x);
float ref_powf(float x, float y);
double ref_atan2(double y, double x);
double ref_pow(double x, double y);
double ref_cabs(double x, double y);
void ref_sincosf(float x, float* s, float* c);
void ref_sincos(double x, double* s, double* c);
int ref_nint(float x);
int ref_nint_double(double x);
}

#undef BARRACUDA_ORACLE_1
#undef BARRACUDA_ORACLE_2

namespace barracuda::math {
namespace {

template <typename T>
auto bits(T v) {
    return std::bit_cast<std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>(v);
}

// Counts the inputs on which f is not correctly rounded, and names the first.
template <typename T, typename F>
void expect_correctly_rounded(const std::string& what, int n, const T* x, const T* r, F f) {
    int wrong = 0;
    for (int i = 0; i < n; ++i) {
        const T got = f(x[i]);
        if (bits(got) != bits(r[i]) && ++wrong <= 3) {
            ADD_FAILURE() << std::format("{}({:a}) = {:a}, not {:a}", what, x[i], got, r[i]);
        }
    }
    EXPECT_EQ(wrong, 0) << what << " is not correctly rounded on " << wrong << " of " << n
                        << " inputs";
}

template <typename T, typename F>
void expect_correctly_rounded(const std::string& what, int n, const T* x, const T* y, const T* r,
                              F f) {
    int wrong = 0;
    for (int i = 0; i < n; ++i) {
        const T got = f(x[i], y[i]);
        if (bits(got) != bits(r[i]) && ++wrong <= 3) {
            ADD_FAILURE() << std::format("{}({:a}, {:a}) = {:a}, not {:a}", what, x[i], y[i], got,
                                         r[i]);
        }
    }
    EXPECT_EQ(wrong, 0) << what << " is not correctly rounded on " << wrong << " of " << n
                        << " inputs";
}

// Checks math::name and the reference's ref_name, which calls the C
// library's function f, on the oracle of f.
#define BARRACUDA_CHECK_1(name, f)                                                            \
    expect_correctly_rounded("math::" #name, oracle_##f##_n, oracle_##f##_x, oracle_##f##_r,  \
                             [](auto x) { return name(x); });                                 \
    expect_correctly_rounded("reference " #f, oracle_##f##_n, oracle_##f##_x, oracle_##f##_r, \
                             ref_##f)

TEST(CorrectRounding, Acosf) {
    BARRACUDA_CHECK_1(acos, acosf);
}

TEST(CorrectRounding, Asinf) {
    BARRACUDA_CHECK_1(asin, asinf);
}

TEST(CorrectRounding, Atanf) {
    BARRACUDA_CHECK_1(atan, atanf);
}

TEST(CorrectRounding, Cosf) {
    BARRACUDA_CHECK_1(cos, cosf);
}

TEST(CorrectRounding, Coshf) {
    BARRACUDA_CHECK_1(cosh, coshf);
}

TEST(CorrectRounding, Expf) {
    BARRACUDA_CHECK_1(exp, expf);
}

TEST(CorrectRounding, Logf) {
    BARRACUDA_CHECK_1(log, logf);
}

TEST(CorrectRounding, Log10f) {
    BARRACUDA_CHECK_1(log10, log10f);
}

TEST(CorrectRounding, Sinf) {
    BARRACUDA_CHECK_1(sin, sinf);
}

TEST(CorrectRounding, Sinhf) {
    BARRACUDA_CHECK_1(sinh, sinhf);
}

TEST(CorrectRounding, Tanf) {
    BARRACUDA_CHECK_1(tan, tanf);
}

TEST(CorrectRounding, Tanhf) {
    BARRACUDA_CHECK_1(tanh, tanhf);
}

TEST(CorrectRounding, Cos) {
    BARRACUDA_CHECK_1(cos, cos);
}

TEST(CorrectRounding, Log) {
    BARRACUDA_CHECK_1(log, log);
}

TEST(CorrectRounding, Sin) {
    BARRACUDA_CHECK_1(sin, sin);
}

#undef BARRACUDA_CHECK_1

TEST(CorrectRounding, Atan2f) {
    const auto port = [](float y, float x) { return atan2(y, x); };
    expect_correctly_rounded("math::atan2", oracle_atan2f_n, oracle_atan2f_y, oracle_atan2f_x,
                             oracle_atan2f_r, port);
    expect_correctly_rounded("reference atan2f", oracle_atan2f_n, oracle_atan2f_y, oracle_atan2f_x,
                             oracle_atan2f_r, ref_atan2f);
}

TEST(CorrectRounding, Powf) {
    const auto port = [](float x, float y) { return pow(x, y); };
    expect_correctly_rounded("math::pow", oracle_powf_n, oracle_powf_x, oracle_powf_y,
                             oracle_powf_r, port);
    expect_correctly_rounded("reference powf", oracle_powf_n, oracle_powf_x, oracle_powf_y,
                             oracle_powf_r, ref_powf);
}

TEST(CorrectRounding, Atan2) {
    const auto port = [](double y, double x) { return atan2(y, x); };
    expect_correctly_rounded("math::atan2", oracle_atan2_n, oracle_atan2_y, oracle_atan2_x,
                             oracle_atan2_r, port);
    expect_correctly_rounded("reference atan2", oracle_atan2_n, oracle_atan2_y, oracle_atan2_x,
                             oracle_atan2_r, ref_atan2);
}

TEST(CorrectRounding, Pow) {
    const auto port = [](double x, double y) { return pow(x, y); };
    expect_correctly_rounded("math::pow", oracle_pow_n, oracle_pow_x, oracle_pow_y, oracle_pow_r,
                             port);
    expect_correctly_rounded("reference pow", oracle_pow_n, oracle_pow_x, oracle_pow_y,
                             oracle_pow_r, ref_pow);
}

// ABS of a DOUBLE COMPLEX is hypot of its parts.
TEST(CorrectRounding, Cabs) {
    const auto port = [](double x, double y) { return hypot(x, y); };
    expect_correctly_rounded("math::hypot", oracle_hypot_n, oracle_hypot_x, oracle_hypot_y,
                             oracle_hypot_r, port);
    expect_correctly_rounded("reference cabs", oracle_hypot_n, oracle_hypot_x, oracle_hypot_y,
                             oracle_hypot_r, ref_cabs);
}

// GCC turns the reference's SIN and COS of one argument into one sincos call,
// whose results must equal the port's separate SIN and COS.
TEST(CorrectRounding, Sincosf) {
    const auto sine = [](float x) {
        float s = 0.F;
        float c = 0.F;
        ref_sincosf(x, &s, &c);
        return s;
    };
    const auto cosine = [](float x) {
        float s = 0.F;
        float c = 0.F;
        ref_sincosf(x, &s, &c);
        return c;
    };
    expect_correctly_rounded("reference sincosf (sine)", oracle_sinf_n, oracle_sinf_x,
                             oracle_sinf_r, sine);
    expect_correctly_rounded("reference sincosf (cosine)", oracle_cosf_n, oracle_cosf_x,
                             oracle_cosf_r, cosine);
}

TEST(CorrectRounding, Sincos) {
    const auto sine = [](double x) {
        double s = 0.;
        double c = 0.;
        ref_sincos(x, &s, &c);
        return s;
    };
    const auto cosine = [](double x) {
        double s = 0.;
        double c = 0.;
        ref_sincos(x, &s, &c);
        return c;
    };
    expect_correctly_rounded("reference sincos (sine)", oracle_sin_n, oracle_sin_x, oracle_sin_r,
                             sine);
    expect_correctly_rounded("reference sincos (cosine)", oracle_cos_n, oracle_cos_x, oracle_cos_r,
                             cosine);
}

// NINT, which the reference computes with lroundf and lround, on halfway
// cases, their neighbours, and values beyond int's range.
TEST(Nint, MatchesTheReferenceInBothPrecisions) {
    for (int k = -64; k <= 64; ++k) {
        const double half = k + 0.5;
        for (const double x : {half, std::nextafter(half, 0.), std::nextafter(half, 1e300),
                               static_cast<double>(k) * 0x1p30, static_cast<double>(k) * 0x1p60}) {
            const auto f = static_cast<float>(x);
            EXPECT_EQ(fortran::nint(f), ref_nint(f)) << std::format("NINT({:a})", f);
            EXPECT_EQ(fortran::nint(x), ref_nint_double(x)) << std::format("NINT({:a})", x);
        }
    }
}

}  // namespace
}  // namespace barracuda::math
