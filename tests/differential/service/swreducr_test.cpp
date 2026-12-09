// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREDUCR against the reference for no values. With MPI compiled out it
// copies a never-defined work array into the values, so a reduction of any
// values has no defined result to compare.

#include <gtest/gtest.h>

#include <vector>

#include "fortran/io.hpp"
#include "service/swreduce.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swreducr_(float* arr, const int* ilen, const int* ityprd);

namespace barracuda::swan {
namespace {

TEST(Swreducr, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    for (const int ilen : {0, -3}) {
        std::vector<float> arr = {2.F, 7.F, 1.F, 8.F};
        std::vector<float> arr_ref = arr;
        const int ityprd = 0;
        swreducr(m, io, arr.data(), ilen, ityprd);
        swreducr_(arr_ref.data(), &ilen, &ityprd);
        EXPECT_EQ(differential::mismatches<float>(arr, arr_ref), "") << "ilen " << ilen;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
