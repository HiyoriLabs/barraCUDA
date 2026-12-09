// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWRECVNB against the reference. The serial build receives nothing, with or
// without PARLL: the buffer and the module state are left as they were.

#include <gtest/gtest.h>

#include <vector>

#include "fortran/io.hpp"
#include "service/swexchg.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swrecvnb_(void* iptr, const int* ilen, const int* itype, const int* isource,
                          const int* itag);

namespace barracuda::swan {
namespace {

TEST(Swrecvnb, MatchesReference) {
    for (const bool parll : {false, true}) {
        model::Modules m{};
        m.m_parall.parll = parll;
        m.m_parall.swreal = 7;
        differential::store(m);
        fortran::Io io;

        std::vector<float> buffer = {1.5F, -2.25F, 3.F};
        std::vector<float> buffer_ref = buffer;
        const int ilen = 3;
        const int itype = m.m_parall.swreal;
        const int isource = 2;
        const int itag = 2;
        swrecvnb(m, io, buffer.data(), ilen, itype, isource, itag);
        swrecvnb_(buffer_ref.data(), &ilen, &itype, &isource, &itag);
        EXPECT_EQ(differential::mismatches<float>(buffer, buffer_ref), "") << "parll " << parll;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
