// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// In a program that links barracuda_libm, as the reference does, the C
// library's names reach the shim: their addresses are the shim's rather than
// libm.so.6's, and their results are math.hpp's.

#include "mathlib/math.hpp"

#include <dlfcn.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

// The C library declares cabs in <complex.h>, which C++ code cannot include.
__extension__ typedef _Complex double complex_double;
extern "C" double cabs(complex_double z) noexcept;

namespace barracuda::math {
namespace {

template <typename T>
auto bits(T v) {
    return std::bit_cast<std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>(v);
}

TEST(Libm, TheCLibraryNamesAreTheShims) {
    void* const libm = dlopen("libm.so.6", RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(libm, nullptr);
    const std::pair<const char*, void*> functions[] = {
        {"acosf", reinterpret_cast<void*>(&::acosf)},
        {"asinf", reinterpret_cast<void*>(&::asinf)},
        {"atanf", reinterpret_cast<void*>(&::atanf)},
        {"atan2f", reinterpret_cast<void*>(&::atan2f)},
        {"cosf", reinterpret_cast<void*>(&::cosf)},
        {"coshf", reinterpret_cast<void*>(&::coshf)},
        {"expf", reinterpret_cast<void*>(&::expf)},
        {"logf", reinterpret_cast<void*>(&::logf)},
        {"log10f", reinterpret_cast<void*>(&::log10f)},
        {"powf", reinterpret_cast<void*>(&::powf)},
        {"sinf", reinterpret_cast<void*>(&::sinf)},
        {"sinhf", reinterpret_cast<void*>(&::sinhf)},
        {"tanf", reinterpret_cast<void*>(&::tanf)},
        {"tanhf", reinterpret_cast<void*>(&::tanhf)},
        {"sincosf", reinterpret_cast<void*>(&::sincosf)},
        {"lroundf", reinterpret_cast<void*>(&::lroundf)},
        {"atan2", reinterpret_cast<void*>(static_cast<double (*)(double, double)>(&::atan2))},
        {"cos", reinterpret_cast<void*>(static_cast<double (*)(double)>(&::cos))},
        {"log", reinterpret_cast<void*>(static_cast<double (*)(double)>(&::log))},
        {"pow", reinterpret_cast<void*>(static_cast<double (*)(double, double)>(&::pow))},
        {"sin", reinterpret_cast<void*>(static_cast<double (*)(double)>(&::sin))},
        {"sincos", reinterpret_cast<void*>(&::sincos)},
        {"lround", reinterpret_cast<void*>(static_cast<long (*)(double)>(&::lround))},
        {"cabs", reinterpret_cast<void*>(&::cabs)},
    };
    for (const auto& [name, address] : functions) {
        void* const own = dlsym(libm, name);
        ASSERT_NE(own, nullptr) << name;
        EXPECT_NE(address, own) << name << " is libm.so.6's";
    }
}

// Through function pointers, so the compiler cannot fold or expand the calls.
TEST(Libm, TheCLibraryNamesGiveTheShimsResults) {
    static float (*volatile acosf_)(float) = &::acosf;
    static float (*volatile asinf_)(float) = &::asinf;
    static float (*volatile atanf_)(float) = &::atanf;
    static float (*volatile atan2f_)(float, float) = &::atan2f;
    static float (*volatile cosf_)(float) = &::cosf;
    static float (*volatile coshf_)(float) = &::coshf;
    static float (*volatile expf_)(float) = &::expf;
    static float (*volatile logf_)(float) = &::logf;
    static float (*volatile log10f_)(float) = &::log10f;
    static float (*volatile powf_)(float, float) = &::powf;
    static float (*volatile sinf_)(float) = &::sinf;
    static float (*volatile sinhf_)(float) = &::sinhf;
    static float (*volatile tanf_)(float) = &::tanf;
    static float (*volatile tanhf_)(float) = &::tanhf;
    static void (*volatile sincosf_)(float, float*, float*) = &::sincosf;
    static long (*volatile lroundf_)(float) = &::lroundf;
    static double (*volatile atan2_)(double, double) = &::atan2;
    static double (*volatile cos_)(double) = &::cos;
    static double (*volatile log_)(double) = &::log;
    static double (*volatile pow_)(double, double) = &::pow;
    static double (*volatile sin_)(double) = &::sin;
    static void (*volatile sincos_)(double, double*, double*) = &::sincos;
    static long (*volatile lround_)(double) = &::lround;
    static double (*volatile cabs_)(complex_double) = &::cabs;

    const float x = 0.75F;
    EXPECT_EQ(bits(acosf_(x)), bits(acos(x)));
    EXPECT_EQ(bits(asinf_(x)), bits(asin(x)));
    EXPECT_EQ(bits(atanf_(x)), bits(atan(x)));
    EXPECT_EQ(bits(atan2f_(x, -1.5F)), bits(atan2(x, -1.5F)));
    EXPECT_EQ(bits(cosf_(x)), bits(cos(x)));
    EXPECT_EQ(bits(coshf_(x)), bits(cosh(x)));
    EXPECT_EQ(bits(expf_(x)), bits(exp(x)));
    EXPECT_EQ(bits(logf_(x)), bits(log(x)));
    EXPECT_EQ(bits(log10f_(x)), bits(log10(x)));
    EXPECT_EQ(bits(powf_(x, 2.5F)), bits(pow(x, 2.5F)));
    EXPECT_EQ(bits(sinf_(x)), bits(sin(x)));
    EXPECT_EQ(bits(sinhf_(x)), bits(sinh(x)));
    EXPECT_EQ(bits(tanf_(x)), bits(tan(x)));
    EXPECT_EQ(bits(tanhf_(x)), bits(tanh(x)));
    float s = 0.F;
    float c = 0.F;
    sincosf_(x, &s, &c);
    EXPECT_EQ(bits(s), bits(sin(x)));
    EXPECT_EQ(bits(c), bits(cos(x)));
    EXPECT_EQ(lroundf_(-2.5F), -3);

    const double y = 0.75;
    EXPECT_EQ(bits(atan2_(y, -1.5)), bits(atan2(y, -1.5)));
    EXPECT_EQ(bits(cos_(y)), bits(cos(y)));
    EXPECT_EQ(bits(log_(y)), bits(log(y)));
    EXPECT_EQ(bits(pow_(y, 2.5)), bits(pow(y, 2.5)));
    EXPECT_EQ(bits(sin_(y)), bits(sin(y)));
    double sd = 0.;
    double cd = 0.;
    sincos_(y, &sd, &cd);
    EXPECT_EQ(bits(sd), bits(sin(y)));
    EXPECT_EQ(bits(cd), bits(cos(y)));
    EXPECT_EQ(lround_(2.5), 3);
    const auto z = std::bit_cast<complex_double>(std::array{y, -1.5});
    EXPECT_EQ(bits(cabs_(z)), bits(hypot(y, -1.5)));
}

}  // namespace
}  // namespace barracuda::math
