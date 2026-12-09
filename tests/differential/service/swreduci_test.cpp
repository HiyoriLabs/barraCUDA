// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREDUCI against the reference for no values. With MPI compiled out it
// copies a never-defined work array into the values, so a reduction of any
// values has no defined result to compare.

#include <gtest/gtest.h>

#include <vector>

#include "fortran/io.hpp"
#include "service/swreduce.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swreduci_(int* iarr, const int* ilen, const int* ityprd);

namespace barracuda::swan {
namespace {

TEST(Swreduci, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    for (const int ilen : {0, -3}) {
        std::vector<int> iarr = {2, 7, 1, 8};
        std::vector<int> iarr_ref = iarr;
        const int ityprd = 0;
        swreduci(m, io, iarr.data(), ilen, ityprd);
        swreduci_(iarr_ref.data(), &ilen, &ityprd);
        EXPECT_EQ(differential::mismatches<int>(iarr, iarr_ref), "") << "ilen " << ilen;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
