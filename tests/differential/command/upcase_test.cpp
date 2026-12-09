// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// UPCASE against the reference: letters, digits, punctuation and bytes
// outside ASCII, with and without the trace.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>

#include "command/upcase.hpp"
#include "scenario.hpp"

extern "C" void upcase_(char* charst, std::size_t charst_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;

class Upcase : public differential::command::ScenarioTest {};

TEST_F(Upcase, MatchesReference) {
    const std::string texts[] = {"",
                                 "a",
                                 "Z",
                                 "abcdefghijklmnopqrstuvwxyz",
                                 "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                 "Compute nonStat 12:00 'q.e.d.' {[@`]}",
                                 std::string("tab\there \x7f\x80\xe9\xff", 13)};
    for (const std::string& text : texts) {
        for (const int itrace : {0, 2}) {
            // Four calls, so the trace stops once the entry count passes ITRACE.
            expect_same({.setup = [itrace](model::Modules& m) { m.ocpcomm4.itrace = itrace; },
                         .swan =
                             [&text](Outputs& out) {
                                 for (int call = 0; call < 4; ++call) {
                                     std::string charst = text;
                                     upcase_(charst.data(), charst.size());
                                     out.add("CHARST", charst);
                                 }
                             },
                         .port =
                             [&text](model::Modules& m, fortran::Io& io, Outputs& out) {
                                 for (int call = 0; call < 4; ++call) {
                                     std::string charst = text;
                                     upcase(m, io, charst);
                                     out.add("CHARST", charst);
                                 }
                             }},
                        describe("UPCASE '", text, "' with ITRACE ", itrace));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
