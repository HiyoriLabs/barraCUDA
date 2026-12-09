#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The one place ported code gets its math functions from. Every function is
// correctly rounded, so its result is the same whichever library computes
// it: the transcendental functions are CORE-MATH's (third_party/core-math),
// and the exact ones are our own. The reference SWAN calls the same functions
// under the C library's names (libm.cpp), so it rounds as the port does, and
// device code calls the same functions compiled for the device.
//
// gfortran calls the float function for a REAL argument and the double one
// for DOUBLE PRECISION, so each function comes in the precisions SWAN calls
// it in. The overloads must never mix: pass float to get float.

#include <climits>
#include <cmath>

// Under nvcc, the functions here are __host__ __device__.
#include "mathlib/hd.hpp"

// CORE-MATH's functions, which never throw. The host calls the ones that GCC
// compiles from third_party/core-math as C functions (barracuda_mathlib).
// Device code calls the ones that nvcc compiles from the same files for the
// device (barracuda_mathlib_device), under the same names with C++ linkage:
// nvcc gives each device function a host stub of its name, which with C
// linkage would clash with the host's function.
#if defined(__CUDA_ARCH__)
#define BARRACUDA_CORE_MATH __device__
#else
#define BARRACUDA_CORE_MATH extern "C"
#endif
BARRACUDA_CORE_MATH float cr_acosf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_asinf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_atanf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_atan2f(float y, float x) noexcept;
BARRACUDA_CORE_MATH float cr_cosf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_coshf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_expf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_logf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_log10f(float x) noexcept;
BARRACUDA_CORE_MATH float cr_powf(float x, float y) noexcept;
BARRACUDA_CORE_MATH float cr_sinf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_sinhf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_tanf(float x) noexcept;
BARRACUDA_CORE_MATH float cr_tanhf(float x) noexcept;
BARRACUDA_CORE_MATH double cr_atan2(double y, double x) noexcept;
BARRACUDA_CORE_MATH double cr_cos(double x) noexcept;
BARRACUDA_CORE_MATH double cr_hypot(double x, double y) noexcept;
BARRACUDA_CORE_MATH double cr_log(double x) noexcept;
BARRACUDA_CORE_MATH double cr_pow(double x, double y) noexcept;
BARRACUDA_CORE_MATH double cr_sin(double x) noexcept;
#undef BARRACUDA_CORE_MATH

namespace barracuda::math {

// IEEE 754 square root is correctly rounded on every target, so it needs no
// library: the host and the device compute it in hardware.
BARRACUDA_HD inline float sqrt(float x) {
    return std::sqrt(x);
}
BARRACUDA_HD inline double sqrt(double x) {
    return std::sqrt(x);
}
BARRACUDA_HD inline float exp(float x) {
    return cr_expf(x);
}
BARRACUDA_HD inline float log(float x) {
    return cr_logf(x);
}
BARRACUDA_HD inline double log(double x) {
    return cr_log(x);
}
BARRACUDA_HD inline float log10(float x) {
    return cr_log10f(x);
}
BARRACUDA_HD inline float pow(float x, float y) {
    return cr_powf(x, y);
}
BARRACUDA_HD inline double pow(double x, double y) {
    return cr_pow(x, y);
}
BARRACUDA_HD inline float sin(float x) {
    return cr_sinf(x);
}
BARRACUDA_HD inline double sin(double x) {
    return cr_sin(x);
}
BARRACUDA_HD inline float cos(float x) {
    return cr_cosf(x);
}
BARRACUDA_HD inline double cos(double x) {
    return cr_cos(x);
}
BARRACUDA_HD inline float tan(float x) {
    return cr_tanf(x);
}
BARRACUDA_HD inline float asin(float x) {
    return cr_asinf(x);
}
BARRACUDA_HD inline float acos(float x) {
    return cr_acosf(x);
}
BARRACUDA_HD inline float atan(float x) {
    return cr_atanf(x);
}
BARRACUDA_HD inline float atan2(float y, float x) {
    return cr_atan2f(y, x);
}
BARRACUDA_HD inline double atan2(double y, double x) {
    return cr_atan2(y, x);
}
BARRACUDA_HD inline float sinh(float x) {
    return cr_sinhf(x);
}
BARRACUDA_HD inline float cosh(float x) {
    return cr_coshf(x);
}
BARRACUDA_HD inline float tanh(float x) {
    return cr_tanhf(x);
}
// ABS of a DOUBLE COMPLEX x + iy, which gfortran computes with cabs.
BARRACUDA_HD inline double hypot(double x, double y) {
    return cr_hypot(x, y);
}

namespace detail {

// x rounded to the nearest integer, halfway cases away from zero, for |x|
// below 2**63. The conversions are exact: below 2**(p-1), with p the
// precision, the truncated value fits in the format, and above it x is
// already an integer.
template <typename T>
BARRACUDA_HD long round_away(T x) {
    long r = static_cast<long>(x);
    const T fraction = x - static_cast<T>(r);
    if (fraction >= T(0.5)) {
        ++r;
    } else if (fraction <= T(-0.5)) {
        --r;
    }
    return r;
}

}  // namespace detail

// lroundf and lround, which gfortran calls for NINT, with glibc's results on
// x86-64: LONG_MIN for a NaN, an infinity or a value that long cannot hold.
BARRACUDA_HD inline long lround(float x) {
    return std::fabs(x) < 0x1p63F ? detail::round_away(x) : LONG_MIN;
}
BARRACUDA_HD inline long lround(double x) {
    return std::fabs(x) < 0x1p63 ? detail::round_away(x) : LONG_MIN;
}

}  // namespace barracuda::math
