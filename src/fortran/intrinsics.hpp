#pragma once

// Fortran intrinsics and operators with the exact results of the reference
// build: gfortran 13 at -O2 with -ffp-contract=off and without fast-math.
//
// Powers follow what that build emits, so translate each ** by its exponent:
//
//   X**2, X**2., X**(-1)            square<>/x*x, 1.f/x: the front end, or the
//                                   -O2 folding of powf(x, 2.f), expands these
//   X**N, N a constant from 3 up    powi<N>(x): GCC's powi_table chain
//   X**K, K an integer variable     powi(x, k): libgcc's __powisf2/__powidf2
//   X**Y, Y real but not -1..2      math::pow(x, y): powf or pow

#include "mathlib/hd.hpp"
#include "mathlib/math.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace barracuda::fortran {

// NINT: gfortran calls lroundf or lround, which round half away from zero,
// and keeps the low 32 bits of the result.
BARRACUDA_HD inline int nint(float x) {
    return static_cast<int>(math::lround(x));
}
BARRACUDA_HD inline int nint(double x) {
    return static_cast<int>(math::lround(x));
}

// FLOOR of a REAL: INT(A), minus one when that is above A, as gfortran
// expands it. INT(A) is cvttss2si, which gives INT_MIN for NaN and for
// values outside int's range, so FLOOR(NaN) wraps round to INT_MAX.
BARRACUDA_HD inline int floor(float a) {
    const int t = a >= -2147483648.F && a < 2147483648.F ? static_cast<int>(a)
                                                         : std::numeric_limits<int>::min();
    return static_cast<float>(t) <= a ? t : static_cast<int>(static_cast<unsigned>(t) - 1U);
}

// MOD for reals is fmod, exact in IEEE arithmetic. For integers it is C++'s %.
BARRACUDA_HD inline float mod(float a, float p) {
    return std::fmod(a, p);
}
BARRACUDA_HD inline double mod(double a, double p) {
    return std::fmod(a, p);
}
BARRACUDA_HD inline int mod(int a, int p) {
    return a % p;
}

// MODULO for reals, as gfortran expands it (trans-intrinsic.cc): fmod, plus p
// when the operands' signs differ, and a zero result takes p's sign.
BARRACUDA_HD inline float modulo(float a, float p) {
    const float r = std::fmod(a, p);
    if (r != 0.F) {
        return (a < 0.F) != (p < 0.F) ? r + p : r;
    }
    return std::copysign(0.F, p);
}
BARRACUDA_HD inline double modulo(double a, double p) {
    const double r = std::fmod(a, p);
    if (r != 0.) {
        return (a < 0.) != (p < 0.) ? r + p : r;
    }
    return std::copysign(0., p);
}
// MODULO for integers is GCC's FLOOR_MOD_EXPR: the result has p's sign.
BARRACUDA_HD inline int modulo(int a, int p) {
    const int r = a % p;
    return r != 0 && (r < 0) != (p < 0) ? r + p : r;
}

// MIN and MAX of two reals as the reference computes them. gfortran leaves
// MIN(A,B) and MAX(A,B) undefined for a NaN or a pair of zeros, and the -O2
// build emits each as minss or maxss (minsd and maxsd for DOUBLE PRECISION,
// minps and maxps where it vectorises) with either operand in the
// destination, as register allocation left them. The instructions keep the
// destination only when the comparison holds, so they return the source when
// either operand is NaN or both are zeros.
//
// minss(x, y) and maxss(x, y) are those instructions with x in the
// destination and y the source: "minss y, x" in AT&T syntax. Each MIN or MAX
// of reals takes its operands in the order of the reference's instruction,
// which a comment at the call site cites; tools/minmax_audit.py lists them.
// std::min(a, b) and std::max(a, b) are minss(b, a) and maxss(b, a), and
// fminf and fmaxf differ again, so use neither for a real MIN or MAX.
template <typename T>
BARRACUDA_HD constexpr T minss(T x, T y) {
    static_assert(std::is_floating_point_v<T>);
    return x < y ? x : y;
}
template <typename T>
BARRACUDA_HD constexpr T maxss(T x, T y) {
    static_assert(std::is_floating_point_v<T>);
    return x > y ? x : y;
}

// SIGN(A, B): |A| with the sign of B. gfortran honours the sign of a zero B.
BARRACUDA_HD inline float sign(float a, float b) {
    return std::copysign(std::fabs(a), b);
}
BARRACUDA_HD inline double sign(double a, double b) {
    return std::copysign(std::fabs(a), b);
}
BARRACUDA_HD inline int sign(int a, int b) {
    return b >= 0 ? std::abs(a) : -std::abs(a);
}

// CEILING of a REAL: INT(A), plus one when that is below A, as gfortran
// expands it. INT(A) is cvttss2si, which gives INT_MIN for NaN and for
// values outside int's range, so CEILING(NaN) is INT_MIN + 1.
BARRACUDA_HD inline int ceiling(float a) {
    const int t = a >= -2147483648.F && a < 2147483648.F ? static_cast<int>(a)
                                                         : std::numeric_limits<int>::min();
    return static_cast<float>(t) >= a ? t : t + 1;
}

namespace detail {

// GCC's powi_table (gcc/tree-ssa-math-opts.cc): x**n is computed as
// x**(n - powi_table[n]) * x**powi_table[n], each power once.
inline constexpr std::array<unsigned char, 256> kPowiTable = {
    0,   1,   1,   2,   2,   3,   3,   4,   4,   6,   5,   6,   6,   10,  7,   9,   8,   16,  9,
    16,  10,  12,  11,  13,  12,  17,  13,  18,  14,  24,  15,  26,  16,  17,  17,  19,  18,  33,
    19,  26,  20,  25,  21,  40,  22,  27,  23,  44,  24,  32,  25,  34,  26,  29,  27,  44,  28,
    31,  29,  34,  30,  60,  31,  36,  32,  64,  33,  34,  34,  46,  35,  37,  36,  65,  37,  50,
    38,  48,  39,  69,  40,  49,  41,  43,  42,  51,  43,  58,  44,  64,  45,  47,  46,  59,  47,
    76,  48,  65,  49,  66,  50,  67,  51,  66,  52,  70,  53,  74,  54,  104, 55,  74,  56,  64,
    57,  69,  58,  78,  59,  68,  60,  61,  61,  80,  62,  75,  63,  68,  64,  65,  65,  128, 66,
    129, 67,  90,  68,  73,  69,  131, 70,  94,  71,  88,  72,  128, 73,  98,  74,  132, 75,  121,
    76,  102, 77,  124, 78,  132, 79,  106, 80,  97,  81,  160, 82,  99,  83,  134, 84,  86,  85,
    95,  86,  160, 87,  100, 88,  113, 89,  98,  90,  107, 91,  122, 92,  111, 93,  102, 94,  126,
    95,  150, 96,  128, 97,  130, 98,  133, 99,  195, 100, 128, 101, 123, 102, 164, 103, 138, 104,
    145, 105, 146, 106, 109, 107, 149, 108, 200, 109, 146, 110, 170, 111, 157, 112, 128, 113, 130,
    114, 182, 115, 132, 116, 200, 117, 132, 118, 158, 119, 206, 120, 240, 121, 162, 122, 147, 123,
    152, 124, 166, 125, 214, 126, 138, 127, 153,
};

// x**N by that chain, unrolled at compile time. GCC computes each power
// once; computing one again gives the same value.
template <unsigned N, typename T>
BARRACUDA_HD T powi_chain(T x) {
    if constexpr (N == 1) {
        return x;
    } else if constexpr (N < 256) {
        return powi_chain<N - kPowiTable[N]>(x) * powi_chain<kPowiTable[N]>(x);
    } else if constexpr ((N & 1U) != 0) {
        return powi_chain<N - (N & 7U)>(x) * powi_chain<(N & 7U)>(x);
    } else {
        const T half = powi_chain<(N >> 1U)>(x);
        return half * half;
    }
}

}  // namespace detail

// X**N for a constant integer N: the multiplication chain GCC emits at -O2.
// A negative N divides 1 by the positive power.
template <int N, typename T>
BARRACUDA_HD T powi(T x) {
    static_assert(std::is_floating_point_v<T>);
    if constexpr (N == 0) {
        return T{1};
    } else {
        constexpr unsigned n = N < 0 ? static_cast<unsigned>(-N) : static_cast<unsigned>(N);
        const T result = detail::powi_chain<n>(x);
        if constexpr (N < 0) {
            return T{1} / result;
        } else {
            return result;
        }
    }
}

// X**K for an integer variable K: libgcc's __powisf2 and __powidf2.
template <typename T>
BARRACUDA_HD T powi(T x, int m) {
    static_assert(std::is_floating_point_v<T>);
    unsigned n = m < 0 ? 0U - static_cast<unsigned>(m) : static_cast<unsigned>(m);
    T y = (n % 2U) != 0 ? x : T{1};
    while ((n >>= 1U) != 0) {
        x = x * x;
        if ((n % 2U) != 0) {
            y = y * x;
        }
    }
    return m < 0 ? T{1} / y : y;
}

// I**J for integers: gfortran's _gfortran_pow_i4_i4.
BARRACUDA_HD inline int powi(int base, int exponent) {
    if (exponent < 0) {
        if (base == 1) {
            return 1;
        }
        if (base == -1) {
            return (exponent % 2) != 0 ? -1 : 1;
        }
        return 0;
    }
    int result = 1;
    auto e = static_cast<unsigned>(exponent);
    int x = base;
    for (;;) {
        if ((e & 1U) != 0) {
            result *= x;
        }
        e >>= 1U;
        if (e == 0) {
            break;
        }
        x *= x;
    }
    return result;
}

}  // namespace barracuda::fortran
