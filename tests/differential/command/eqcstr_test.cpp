// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EQCSTR against the reference: equal and differing strings, case, and a
// first string shorter than the second, with and without the trace.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <utility>

#include "command/eqcstr.hpp"
#include "scenario.hpp"

extern "C" int eqcstr_(const char* str1, const char* str2, std::size_t str1_len,
                       std::size_t str2_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;

class Eqcstr : public differential::command::ScenarioTest {};

TEST_F(Eqcstr, MatchesReference) {
    const std::pair<std::string, std::string> pairs[] = {{"COMPUTE", "COMPUTE"},
                                                         {"compute", "COMP"},
                                                         {"Comp", "cOMPUTE"},
                                                         {"COMPUTE", "COMPX"},
                                                         {"", ""},
                                                         {"ABC", ""},
                                                         {"a-b_c.1", "A-B_C.1"},
                                                         {"A1", "A2"},
                                                         {"x y", "X Y"},
                                                         {"\xe9t\xe9", "\xe9T"}};
    for (const auto& [str1, str2] : pairs) {
        for (const int itrace : {0, 3}) {
            expect_same({.setup = [itrace](model::Modules& m) { m.ocpcomm4.itrace = itrace; },
                         .swan =
                             [&](Outputs& out) {
                                 for (int call = 0; call < 2; ++call) {
                                     out.add("EQCSTR", eqcstr_(str1.data(), str2.data(),
                                                               str1.size(), str2.size()) != 0);
                                 }
                             },
                         .port =
                             [&](model::Modules& m, fortran::Io& io, Outputs& out) {
                                 for (int call = 0; call < 2; ++call) {
                                     out.add("EQCSTR", eqcstr(m, io, str1, str2));
                                 }
                             }},
                        describe("EQCSTR ('", str1, "', '", str2, "') with ITRACE ", itrace));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
