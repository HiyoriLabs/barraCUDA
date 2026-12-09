// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWMTLB against the reference: ranges that are long, single, empty and
// negative.

#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/swmtlb.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swmtlb_(const int* n1, const int* n2, int* m1, int* m2);

namespace barracuda::swan {
namespace {

TEST(Swmtlb, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    const std::vector<std::pair<int, int>> ranges = {
        {1, 10}, {5, 5}, {3, 1}, {-4, 7}, {0, 0}, {-9, -12}, {2, 100000}, {-100000, -3},
    };
    for (const auto& [n1, n2] : ranges) {
        int m1 = -7;
        int m2 = -7;
        int m1_ref = -7;
        int m2_ref = -7;
        swmtlb(m, io, n1, n2, m1, m2);
        swmtlb_(&n1, &n2, &m1_ref, &m2_ref);
        EXPECT_EQ(m1, m1_ref) << n1 << ".." << n2;
        EXPECT_EQ(m2, m2_ref) << n1 << ".." << n2;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
