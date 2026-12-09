// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The C library's names for the math functions that the reference SWAN calls,
// served by the shim. Linked into the reference ahead of the C library
// (cmake/SwanReference.cmake), these definitions take the place of libm's, so
// the reference rounds exactly as the port does.
// tests/differential/mathlib/check_symbols.cmake fails if the reference calls
// a math-library function that is not defined here.

#include "mathlib/math.hpp"

namespace math = barracuda::math;

// gfortran passes a DOUBLE COMPLEX as C's double _Complex.
__extension__ typedef _Complex double complex_double;

extern "C" {

float acosf(float x) noexcept {
    return math::acos(x);
}
float asinf(float x) noexcept {
    return math::asin(x);
}
float atanf(float x) noexcept {
    return math::atan(x);
}
float atan2f(float y, float x) noexcept {
    return math::atan2(y, x);
}
float cosf(float x) noexcept {
    return math::cos(x);
}
float coshf(float x) noexcept {
    return math::cosh(x);
}
float expf(float x) noexcept {
    return math::exp(x);
}
float logf(float x) noexcept {
    return math::log(x);
}
float log10f(float x) noexcept {
    return math::log10(x);
}
float powf(float x, float y) noexcept {
    return math::pow(x, y);
}
float sinf(float x) noexcept {
    return math::sin(x);
}
float sinhf(float x) noexcept {
    return math::sinh(x);
}
float tanf(float x) noexcept {
    return math::tan(x);
}
float tanhf(float x) noexcept {
    return math::tanh(x);
}
double atan2(double y, double x) noexcept {
    return math::atan2(y, x);
}
double cos(double x) noexcept {
    return math::cos(x);
}
double log(double x) noexcept {
    return math::log(x);
}
double pow(double x, double y) noexcept {
    return math::pow(x, y);
}
double sin(double x) noexcept {
    return math::sin(x);
}

// GCC turns a SIN and a COS of one argument into one sincos call. Each result
// is correctly rounded, so it equals the separate call that the port makes.
void sincosf(float x, float* s, float* c) noexcept {
    *s = math::sin(x);
    *c = math::cos(x);
}
void sincos(double x, double* s, double* c) noexcept {
    *s = math::sin(x);
    *c = math::cos(x);
}

// NINT.
long lroundf(float x) noexcept {
    return math::lround(x);
}
long lround(double x) noexcept {
    return math::lround(x);
}

// ABS of a DOUBLE COMPLEX: hypot of its parts, which C99 Annex G requires.
double cabs(complex_double z) noexcept {
    return math::hypot(__real__ z, __imag__ z);
}

}  // extern "C"
