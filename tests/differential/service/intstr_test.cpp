// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INTSTR against the reference: zero, the values at both ends of every
// length from one to nine digits and others between, and negative values,
// whose one character CHAR takes from the low byte of IVAL + 48, from -1
// down to the INTEGER minimum, NUL and bytes above 127 among them. From
// 10**9 up INTSTR takes 10**10, which overflows the INTEGER range in SWAN
// and in the port, so the positive values stop at 999999999. Both leave
// IVAL 0.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fortran/character.hpp"
#include "service/intstr.hpp"

// CHARACTER*20 FUNCTION INTSTR (IVAL): gfortran passes the result and its
// length ahead of the argument.
extern "C" void intstr_(char* result, std::size_t result_len, int* ival);

namespace barracuda::swan {
namespace {

void compare(int value) {
    int ival_ref = value;
    std::array<char, 20> ref{};
    intstr_(ref.data(), ref.size(), &ival_ref);
    int ival_port = value;
    const fortran::Character<20> port = intstr(ival_port);
    EXPECT_EQ(port.str(), std::string(ref.data(), ref.size())) << "IVAL " << value;
    EXPECT_EQ(ival_port, ival_ref) << "IVAL " << value;
}

TEST(Intstr, Zero) {
    compare(0);
}

TEST(Intstr, Lengths) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int low = 1;
    for (int digits = 1; digits <= 9; ++digits) {
        const int high = (low * 10) - 1;
        for (const int value : {low, low + 1, high - 1, high}) {
            compare(value);
        }
        std::uniform_int_distribution<int> value(low, high);
        for (int trial = 0; trial < 20; ++trial) {
            compare(value(rng));
        }
        low = low * 10;
    }
}

TEST(Intstr, Negative) {
    std::vector<int> values = {-1,
                               -9,
                               -10,
                               -47,
                               -48,
                               -49,
                               -100,
                               -128,
                               -255,
                               -256,
                               -999999999,
                               -1000000000,
                               std::numeric_limits<int>::min() + 1,
                               std::numeric_limits<int>::min()};
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> value(std::numeric_limits<int>::min(), -1);
    for (int trial = 0; trial < 40; ++trial) {
        values.push_back(value(rng));
    }
    for (const int v : values) {
        compare(v);
    }
}

}  // namespace
}  // namespace barracuda::swan
