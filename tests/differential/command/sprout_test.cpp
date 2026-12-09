// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPROUT against the reference, called as SWREAD calls it, command after
// command in one session: a set of output locations, which SWREPS reads,
// output requests on it, which SWREOQ reads, SITES and LINE, which SWAN no
// longer has, and keywords none of them knows; and the commands after a
// terminating error, which SPROUT leaves unread unless MAXERR is -1, with
// trace output.

#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command/sprout.hpp"
#include "session.hpp"

extern "C" void sprout_(int* found, float* botlev, float* watlev);

namespace barracuda::swan {
namespace {

using differential::command::command_lines;

// A regular computational grid of 4 by 3 meshes.
void grid(model::Modules& m) {
    m.swcomm2.optg = 1;
    m.m_parall.mxcgl = 5;
    m.m_parall.mycgl = 4;
    m.swcomm3.dx = 100.F;
    m.swcomm3.dy = 50.F;
}

class Sprout : public differential::command::SessionTest {
protected:
    // Reads the commands, one a line, as SWREAD does.
    void expect_reads(std::string input, std::string_view what,
                      std::function<void(model::Modules&)> setup = grid) {
        expect_same(command_lines(
                        std::move(input), std::move(setup),
                        [](int& found) { sprout_(&found, nullptr, nullptr); },
                        [](model::Modules& m, fortran::Io& io, bool& found) {
                            sprout(m, io, found, nullptr, nullptr);
                        }),
                    what);
    }
};

TEST_F(Sprout, Commands) {
    expect_reads(
        "GROUP 'g' SUBGRID 0 4 0 3\n"
        "TABLE 'g' NOHEAD 't' HS DEP\n"
        "BLOCK 'g' NOHEAD 'b'\n"
        "SPEC 'g' 's'\n"
        "PLOT 'g'\n"
        "SITES 's' 1 2\n"
        "PLACES\n"
        "LINE 'l'\n"
        "SI\n"
        "PL\n"
        "LI\n"
        "QQQ 'x'\n",
        "output locations, output requests and keywords SWAN no longer has");
}

TEST_F(Sprout, TerminatingError) {
    const std::string input =
        "GROUP 'g' 0 4 0 3\n"
        "BLOCK 'g' HEAD 'b.mat'\n"
        "SITES\n"
        "TABLE 'g' NOHEAD 't' HS\n"
        "GROUP 'h' 0 1 0 1\n";
    expect_reads(input, "commands after a terminating error");
    expect_reads(input, "with trace output", [](model::Modules& m) {
        grid(m);
        m.ocpcomm4.itrace = 40;
        m.ocpcomm4.ltrace = true;
    });
    expect_reads(input, "with MAXERR -1", [](model::Modules& m) {
        grid(m);
        m.ocpcomm4.maxerr = -1;
    });
}

}  // namespace
}  // namespace barracuda::swan
