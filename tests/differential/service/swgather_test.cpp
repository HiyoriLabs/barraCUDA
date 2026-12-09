// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWGATHER against the reference, serial, with and without the trace, which
// STRACE writes to PRTEST and the screen until ITRACE calls have written it.
// The values to gather stay as they were. With PARLL set, the serial build
// reads the counts of the nodes undefined (swgather.cpp), so no case sets
// it.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "service/swgather.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swgather_(void* ioptr, const int* iolen, void* iiptr, const int* iilen,
                          const int* itype);

namespace barracuda::swan {
namespace {

struct Values {
    std::vector<int> gathered = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int> ints = {3, -1, 4, 1};
};

std::string compare(const std::string& name, bool ltrace, int itrace) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Values port;
    Values ref;
    constexpr int kCalls = 3;

    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.m_parall.swint = 6;
        m.ocpcomm4.ltrace = ltrace;
        m.ocpcomm4.itrace = itrace;
    };
    c.reference = [&] {
        differential::store(m);
        for (int call = 0; call < kCalls; ++call) {
            const int iolen = static_cast<int>(ref.gathered.size());
            const int iilen = static_cast<int>(ref.ints.size());
            swgather_(ref.gathered.data(), &iolen, ref.ints.data(), &iilen, &m.m_parall.swint);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < kCalls; ++call) {
            swgather(port_after, io, port.gathered.data(), static_cast<int>(port.gathered.size()),
                     port.ints.data(), static_cast<int>(port.ints.size()),
                     port_after.m_parall.swint);
        }
    };
    c.differences = [&] {
        std::string text = differential::mismatches<int>(port.gathered, ref.gathered);
        text += differential::mismatches<int>(port.ints, ref.ints);
        return text + differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

TEST(Swgather, Serial) {
    EXPECT_EQ(compare("serial", false, 0), "");
}

TEST(Swgather, Trace) {
    EXPECT_EQ(compare("trace", true, 2), "");
    EXPECT_EQ(compare("itrace only", false, 5), "");
}

}  // namespace
}  // namespace barracuda::swan
