#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What CORE-MATH takes from the C library and GCC, for the device. Each file
// of core_math_device.patch includes this first, so the copies of CORE-MATH
// that the device compiles keep upstream's code, calls included.

#include <errno.h>
#include <fenv.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// The device has no floating-point environment. Each instruction holds its
// own rounding mode, round to nearest in all of CORE-MATH's, and none raises
// an exception flag. CORE-MATH reads the rounding mode only to pick the code
// for the other modes, and reads and sets flags only to leave them as IEEE 754
// requires, never to decide a result. So here the mode is always to nearest,
// as it is on the host, and every flag stays clear.
__device__ static inline int core_math_device_fegetround() {
    return FE_TONEAREST;
}
__device__ static inline int core_math_device_excepts(int) {
    return 0;
}
__device__ static inline int core_math_device_env(fenv_t*) {
    return 0;
}
__device__ static inline int core_math_device_get_flags(fexcept_t* flags, int) {
    *flags = 0;
    return 0;
}
__device__ static inline int core_math_device_set_flags(const fexcept_t*, int) {
    return 0;
}
#define fegetround core_math_device_fegetround
#define feraiseexcept core_math_device_excepts
#define feclearexcept core_math_device_excepts
#define fetestexcept core_math_device_excepts
#define feholdexcept core_math_device_env
#define feupdateenv core_math_device_env
#define fegetexceptflag core_math_device_get_flags
#define fesetexceptflag core_math_device_set_flags

// The GCC builtins that nvcc lacks in device code. CORE-MATH counts trailing
// zeros only of nonzero values, which __ffs and __ffsll number from 1, and
// rint rounds ties to even in the device's rounding mode, as roundeven does.
__device__ static inline int core_math_device_ctz(unsigned x) {
    return __ffs(static_cast<int>(x)) - 1;
}
__device__ static inline int core_math_device_ctzll(unsigned long long x) {
    return __ffsll(static_cast<long long>(x)) - 1;
}
#define __builtin_ctz core_math_device_ctz
#define __builtin_ctzll core_math_device_ctzll
#define __builtin_roundeven rint

// IEEE 754's abs and copySign change only the sign bit, of a NaN too, as the
// host's do, and CORE-MATH reads the bits of |x|: cos takes |NaN| for a
// finite number unless its sign bit is clear. The device's abs and copysign
// leave a NaN's sign as it was, so here they set the sign bit themselves.
__device__ static inline float core_math_device_fabsf(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7fffffffU);
}
__device__ static inline double core_math_device_fabs(double x) {
    return __longlong_as_double(__double_as_longlong(x) & 0x7fffffffffffffffLL);
}
__device__ static inline float core_math_device_copysignf(float x, float y) {
    return __uint_as_float((__float_as_uint(x) & 0x7fffffffU) | (__float_as_uint(y) & 0x80000000U));
}
__device__ static inline double core_math_device_copysign(double x, double y) {
    return __longlong_as_double((__double_as_longlong(x) & 0x7fffffffffffffffLL) |
                                (__double_as_longlong(y) & ~0x7fffffffffffffffLL));
}
#define __builtin_fabsf core_math_device_fabsf
#define __builtin_fabs core_math_device_fabs
#define __builtin_copysignf core_math_device_copysignf
#define __builtin_copysign core_math_device_copysign

// CORE-MATH prints the inputs that it cannot round, which it does only for
// the atan2 cases in third_party/core-math/README.md, and calls exit. The
// device cannot exit, so it traps: the kernel stops and its launch fails.
[[noreturn]] __device__ static inline void core_math_device_exit(int) {
    __trap();
    __builtin_unreachable();
}
#define exit core_math_device_exit
