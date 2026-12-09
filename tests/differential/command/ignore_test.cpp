// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// IGNORE against the reference: command files read keyword by keyword,
// ignoring a keyword, abbreviated or not, and keywords and data it does not
// ignore, with IGNORE's test output.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>

#include "command/ignore.hpp"
#include "scenario.hpp"

extern "C" void ignore_(const char* string, std::size_t string_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Ignore : public differential::command::ScenarioTest {};

constexpr int kMaxCalls = 12;

// Whether to stop reading, after the end of the file. At the end of a line,
// the next item comes from a new line, as NWLINE arranges in SWAN.
bool after_call(Outputs& out, const model::Modules& m, bool& next_line) {
    add_item(out, m);
    next_line = m.ocpcomm1.eltype == "EOR" && m.ocpcomm1.karnr > model::Ocpcomm1::lineln;
    return m.ocpcomm1.eltype == "EOF";
}

// A keyword IGNORE leaves is used, as the command that reads it would.
void use(model::Modules& m) {
    if (m.ocpcomm1.eltype == "KEY") {
        m.ocpcomm1.eltype = "USED";
    }
}

TEST_F(Ignore, MatchesReference) {
    const std::string inputs[] = {
        "COMPUTE\n", "OTHER COMPUTE\n", "\n", "", "1 COMPUTE\n", "comp\n",
    };
    for (const std::string& input : inputs) {
        for (const std::string string : {"COMP", "COMPUTE", ""}) {
            for (const int itest : {0, 60}) {
                const auto setup = [itest](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = itest;
                };
                expect_same({.input = input,
                             .setup = setup,
                             .swan =
                                 [&string](Outputs& out) {
                                     bool next_line = false;
                                     for (int call = 0; call < kMaxCalls; ++call) {
                                         if (next_line) {
                                             change_reference(
                                                 [](model::Modules& s) { s.ocpcomm1.karnr = 0; });
                                         }
                                         ignore_(string.data(), string.size());
                                         if (after_call(out, reference_state(), next_line)) {
                                             break;
                                         }
                                         change_reference(use);
                                     }
                                 },
                             .port =
                                 [&string](model::Modules& m, fortran::Io& io, Outputs& out) {
                                     bool next_line = false;
                                     for (int call = 0; call < kMaxCalls; ++call) {
                                         if (next_line) {
                                             m.ocpcomm1.karnr = 0;
                                         }
                                         ignore(m, io, string);
                                         if (after_call(out, m, next_line)) {
                                             break;
                                         }
                                         use(m);
                                     }
                                 }},
                            describe("IGNORE ('", string, "') with ITEST ", itest));
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
