// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/concurrent.hpp"

#include <gtest/gtest.h>

#include <utility>
#include <vector>

namespace barracuda::fortran {
namespace {

// The CPU backend keeps SWAN's order because the host runs a DO CONCURRENT
// loop as the DO loop it replaced; a test build reverses it.
TEST(DoConcurrent, RunsInTheDoLoopsOrderOnTheHost) {
    std::vector<int> seen;
    do_concurrent(3, 6, [&](int i) { seen.push_back(i); });
#ifdef BARRACUDA_REVERSED_CONCURRENT
    const std::vector<int> expected{6, 5, 4, 3};
#else
    const std::vector<int> expected{3, 4, 5, 6};
#endif
    EXPECT_EQ(seen, expected);
}

TEST(DoConcurrent, RunsANestWithItsFirstIndexInnermost) {
    std::vector<std::pair<int, int>> seen;
    do_concurrent(1, 2, 5, 7, [&](int i, int j) { seen.emplace_back(i, j); });
#ifdef BARRACUDA_REVERSED_CONCURRENT
    const std::vector<std::pair<int, int>> expected{{2, 7}, {1, 7}, {2, 6}, {1, 6}, {2, 5}, {1, 5}};
#else
    const std::vector<std::pair<int, int>> expected{{1, 5}, {2, 5}, {1, 6}, {2, 6}, {1, 7}, {2, 7}};
#endif
    EXPECT_EQ(seen, expected);
}

TEST(DoConcurrent, RunsNothingOverAnEmptyRange) {
    int calls = 0;
    do_concurrent(1, 0, [&](int) { ++calls; });
    do_concurrent(1, 0, 1, 3, [&](int, int) { ++calls; });
    do_concurrent(1, 3, 2, 1, [&](int, int) { ++calls; });
    EXPECT_EQ(calls, 0);
}

// The host runs the body of on_one_lane once, where it stands.
TEST(OnOneLane, RunsTheBodyOnceOnTheHost) {
    std::vector<int> seen;
    seen.push_back(1);
    on_one_lane([&] { seen.push_back(2); });
    seen.push_back(3);
    EXPECT_EQ(seen, (std::vector<int>{1, 2, 3}));
}

// do_concurrent_if runs its ordinary loop in the DO loop's order in every
// build, and its concurrent loop as do_concurrent does.
TEST(DoConcurrentIf, RunsTheOrdinaryLoopInOrderAndTheConcurrentOneAsDoConcurrent) {
    std::vector<int> ordinary;
    do_concurrent_if(false, 3, 6, [&](int i) { ordinary.push_back(i); });
    EXPECT_EQ(ordinary, (std::vector<int>{3, 4, 5, 6}));
    std::vector<int> concurrent;
    do_concurrent_if(true, 3, 6, [&](int i) { concurrent.push_back(i); });
#ifdef BARRACUDA_REVERSED_CONCURRENT
    const std::vector<int> expected{6, 5, 4, 3};
#else
    const std::vector<int> expected{3, 4, 5, 6};
#endif
    EXPECT_EQ(concurrent, expected);
    int calls = 0;
    do_concurrent_if(false, 1, 0, [&](int) { ++calls; });
    do_concurrent_if(true, 1, 0, [&](int) { ++calls; });
    EXPECT_EQ(calls, 0);
}

}  // namespace
}  // namespace barracuda::fortran
