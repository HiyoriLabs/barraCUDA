// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBROADC against the reference, serial and with PARLL set, with and without
// the trace, which STRACE writes to PRTEST and the screen until ITRACE calls
// have written it, and with ITRACE set but not LTRACE, which SWBROADC checks
// before it calls STRACE. The values to broadcast stay as they were.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "service/swbroadc.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swbroadc_(void* iptr, const int* ilen, const int* itype);

namespace barracuda::swan {
namespace {

struct Values {
    std::vector<int> ints = {3, -1, 4, 1, -5};
    std::vector<float> reals = {2.5F, -0.F, 1.E-30F, 7.F};
};

std::string compare(const std::string& name, bool parll, bool ltrace, int itrace) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Values port;
    Values ref;
    // Four calls, alternating between integers and reals, so that a trace
    // with ITRACE 2 stops after the third.
    constexpr int kCalls = 4;

    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.m_parall.parll = parll;
        m.m_parall.swint = 6;
        m.m_parall.swreal = 7;
        m.ocpcomm4.ltrace = ltrace;
        m.ocpcomm4.itrace = itrace;
    };
    c.reference = [&] {
        differential::store(m);
        for (int call = 0; call < kCalls; ++call) {
            if (call % 2 == 0) {
                const int ilen = static_cast<int>(ref.ints.size());
                swbroadc_(ref.ints.data(), &ilen, &m.m_parall.swint);
            } else {
                const int ilen = static_cast<int>(ref.reals.size());
                swbroadc_(ref.reals.data(), &ilen, &m.m_parall.swreal);
            }
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < kCalls; ++call) {
            if (call % 2 == 0) {
                swbroadc(port_after, io, port.ints.data(), static_cast<int>(port.ints.size()),
                         port_after.m_parall.swint);
            } else {
                swbroadc(port_after, io, port.reals.data(), static_cast<int>(port.reals.size()),
                         port_after.m_parall.swreal);
            }
        }
    };
    c.differences = [&] {
        std::string text = differential::mismatches<int>(port.ints, ref.ints);
        text += differential::mismatches<float>(port.reals, ref.reals);
        return text + differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

TEST(Swbroadc, Serial) {
    EXPECT_EQ(compare("serial", false, false, 0), "");
    EXPECT_EQ(compare("traced", false, true, 2), "");
    EXPECT_EQ(compare("itrace-without-ltrace", false, false, 2), "");
}

TEST(Swbroadc, Parallel) {
    EXPECT_EQ(compare("parallel", true, false, 0), "");
    EXPECT_EQ(compare("traced", true, true, 2), "");
}

}  // namespace
}  // namespace barracuda::swan
