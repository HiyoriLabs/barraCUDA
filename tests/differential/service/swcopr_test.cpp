// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOPR against the reference, for several lengths and for values that a
// copy must keep bit for bit (signed zeros, infinities, NaN payloads),
// checking that nothing past the length is written.

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "service/swcopr.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swcopr_(const float* arr1, float* arr2, const int* length);

namespace barracuda::swan {
namespace {

TEST(Swcopr, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> value(-1000.F, 1000.F);
    const std::vector<float> special = {0.F,
                                        -0.F,
                                        std::numeric_limits<float>::infinity(),
                                        -std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(),
                                        std::bit_cast<float>(std::uint32_t{0x7FC01234U}),
                                        std::numeric_limits<float>::denorm_min()};
    for (const int length : {1, 2, 7, 100}) {
        const auto size = static_cast<std::size_t>(length) + 3;
        std::vector<float> arr1(size);
        for (std::size_t i = 0; i < size; ++i) {
            arr1[i] = i < special.size() ? special[i] : value(rng);
        }
        std::vector<float> arr2(size, -7.F);
        std::vector<float> arr2_ref(size, -7.F);
        swcopr(m, io, arr1.data(), arr2.data(), length);
        swcopr_(arr1.data(), arr2_ref.data(), &length);
        EXPECT_EQ(differential::mismatches<float>(arr2, arr2_ref), "") << "length " << length;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
