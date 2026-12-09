// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREDUCE against the reference. The serial build returns at once unless
// PARLL is set; with it set, the reductions that the serial build can make
// deterministically are those of no values and those of a type that is
// neither SWINT nor SWREAL.

#include <gtest/gtest.h>

#include <vector>

#include "fortran/io.hpp"
#include "service/swreduce.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swreduce_(void* iptr, const int* ilen, const int* itype, const int* ityprd);

namespace barracuda::swan {
namespace {

TEST(Swreduce, MatchesReference) {
    struct Case {
        bool parll;
        int ilen;
        int itype;
    };
    // SWINT 6, SWREAL 7 and SWSUM 3, as MPI might number them.
    const std::vector<Case> cases = {
        {false, 5, 6}, {false, 5, 7}, {false, 0, 6}, {true, 0, 6},
        {true, -2, 7}, {true, 5, 0},  {true, 5, 9},
    };
    for (const Case& c : cases) {
        model::Modules m{};
        m.m_parall.parll = c.parll;
        m.m_parall.swint = 6;
        m.m_parall.swreal = 7;
        m.m_parall.swsum = 3;
        differential::store(m);
        fortran::Io io;

        std::vector<int> iarr = {3, -1, 4, 1, -5, 9};
        std::vector<int> iarr_ref = iarr;
        const int ityprd = m.m_parall.swsum;
        swreduce(m, io, iarr.data(), c.ilen, c.itype, ityprd);
        swreduce_(iarr_ref.data(), &c.ilen, &c.itype, &ityprd);
        EXPECT_EQ(differential::mismatches<int>(iarr, iarr_ref), "")
            << "parll " << c.parll << " ilen " << c.ilen << " itype " << c.itype;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
