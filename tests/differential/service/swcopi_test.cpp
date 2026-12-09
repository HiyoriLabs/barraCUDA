// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOPI against the reference, for several lengths, checking that nothing
// past the length is written.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "service/swcopi.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swcopi_(const int* iarr1, int* iarr2, const int* length);

namespace barracuda::swan {
namespace {

TEST(Swcopi, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> value(-1000000, 1000000);
    for (const int length : {1, 2, 7, 100}) {
        const auto size = static_cast<std::size_t>(length) + 3;
        std::vector<int> iarr1(size);
        for (int& v : iarr1) {
            v = value(rng);
        }
        std::vector<int> iarr2(size, -7);
        std::vector<int> iarr2_ref(size, -7);
        swcopi(m, io, iarr1.data(), iarr2.data(), length);
        swcopi_(iarr1.data(), iarr2_ref.data(), &length);
        EXPECT_EQ(differential::mismatches<int>(iarr2, iarr2_ref), "") << "length " << length;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
