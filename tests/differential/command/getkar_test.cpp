// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GETKAR against the reference: characters of short, long, empty and
// blank-padded lines, tabs, CRLF and bare CR line ends, a last line without a
// newline, the end of the file and a read past it, with the echo to PRINT on
// and off, its test output, and the trace.

#include <gtest/gtest.h>

#include <string>

#include "command/getkar.hpp"
#include "scenario.hpp"

extern "C" void getkar_();

namespace barracuda::swan {
namespace {

using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Getkar : public differential::command::ScenarioTest {};

void record(Outputs& out, const model::Modules& m) {
    out.add("KAR", m.ocpcomm1.kar);
    out.add("KARNR", m.ocpcomm1.karnr);
    out.add("ELTYPE", m.ocpcomm1.eltype);
}

TEST_F(Getkar, MatchesReference) {
    struct Case {
        std::string input;
        // GETKAR is called this many times on each line, from KARNR 0.
        int lines;
        int calls;
    };
    const std::string long_line = std::string(150, 'a') + std::string(40, 'b') + "\n";
    const Case cases[] = {
        {"COMPUTE\n", 1, 10},
        {"a\tb  \n", 1, 6},
        {"\n", 1, 2},
        {long_line, 1, 183},
        {"ab\ncd\n", 3, 3},
        {"ab", 2, 3},
        {"ab\r\ncd\r\n", 2, 4},
        {"ab\rcd\n", 2, 4},
        {"", 1, 2},
        // The second line reads past the end of the file, which ends the
        // program.
        {"", 2, 1},
    };
    for (const Case& c : cases) {
        for (const int itest : {-11, 0, 320}) {
            for (const int itrace : {0, 1}) {
                const auto setup = [=](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = itest;
                    m.ocpcomm4.itrace = itrace;
                };
                expect_same(
                    {.input = c.input,
                     .setup = setup,
                     .swan =
                         [&](Outputs& out) {
                             for (int line = 0; line < c.lines; ++line) {
                                 change_reference([](model::Modules& s) { s.ocpcomm1.karnr = 0; });
                                 for (int call = 0; call < c.calls; ++call) {
                                     getkar_();
                                     record(out, reference_state());
                                 }
                             }
                         },
                     .port =
                         [&](model::Modules& m, fortran::Io& io, Outputs& out) {
                             for (int line = 0; line < c.lines; ++line) {
                                 m.ocpcomm1.karnr = 0;
                                 for (int call = 0; call < c.calls; ++call) {
                                     getkar(m, io);
                                     record(out, m);
                                 }
                             }
                         }},
                    describe(c.lines, " lines, ", c.calls, " GETKAR calls each, ITEST ", itest,
                             ", ITRACE ", itrace));
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
