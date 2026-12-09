// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/array.hpp"

#include <gtest/gtest.h>

#include <array>

namespace barracuda::fortran {
namespace {

TEST(Array, StoresColumnMajorFromEachLowerBound) {
    Array<int, 2> a({Bounds{0, 2}, Bounds{3}});
    ASSERT_EQ(a.size(), 9);
    a(1, 1) = 7;
    a(0, 2) = 8;
    EXPECT_EQ(a.data()[1], 7);
    EXPECT_EQ(a.data()[3], 8);
    EXPECT_EQ(a.lbound(0), 0);
    EXPECT_EQ(a.ubound(0), 2);
    EXPECT_EQ(a.lbound(1), 1);
    EXPECT_EQ(a.ubound(1), 3);
}

TEST(Array, DeallocateForgetsTheShape) {
    Array<float, 1> a({Bounds{4}}, 1.0F);
    ASSERT_TRUE(a.allocated());
    a.deallocate();
    EXPECT_FALSE(a.allocated());
    EXPECT_EQ(a.size(), 0);
}

// SWAN passes AC2(1,1,KCGRD(2)) to a dummy AC2(MDC,MSC): the dummy is the
// spectrum of one grid point.
TEST(ArrayView, ReshapesFromAnElementLikeADummyArgument) {
    Array<float, 3> ac2({Bounds{2}, Bounds{3}, Bounds{4}});
    const ArrayView<float, 2> point(ac2.at(1, 1, 3), {Bounds{2}, Bounds{3}});
    point(2, 3) = 5.0F;
    EXPECT_EQ(ac2(2, 3, 3), 5.0F);
}

TEST(ArrayView, LeavesAnAssumedSizeLastDimensionOpen) {
    std::array<double, 6> storage{};
    const ArrayView<double, 2> v(storage.data(), {Bounds{2}, Bounds{1, kAssumedSize}});
    v(2, 3) = 1.0;
    EXPECT_EQ(storage[5], 1.0);
}

TEST(Fixed, IsOneBasedAndColumnMajor) {
    Fixed<int, 2, 3> f;
    f(2, 1) = 4;
    f(1, 3) = 9;
    EXPECT_EQ(f.data()[1], 4);
    EXPECT_EQ(f.data()[4], 9);
}

TEST(Fixed, FilledSetsEveryElement) {
    const auto f = filled<int, 4>(-1);
    for (int i = 1; i <= 4; ++i) {
        EXPECT_EQ(f(i), -1);
    }
}

}  // namespace
}  // namespace barracuda::fortran
