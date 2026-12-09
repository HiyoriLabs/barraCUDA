// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// KEYWIS against the reference: full and abbreviated keywords, blanks as
// wildcards, case, and each item type, which decides whether a match marks
// the item USED.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>

#include "command/keywis.hpp"
#include "scenario.hpp"

extern "C" int keywis_(const char* string, std::size_t string_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Keywis : public differential::command::ScenarioTest {};

TEST_F(Keywis, MatchesReference) {
    const std::string strings[] = {"COMPUTE", "COMP", "COMPUTEX", "COMPUTE ", "C MP",
                                   "CONST",   "comp", "",         " ",        "COMPUTE1"};
    for (const char* eltype : {"KEY", "USED", "CHAR", "EOR", "INT"}) {
        for (const char* keywrd : {"COMPUTE ", "COMPUTE1", "        "}) {
            for (const std::string& string : strings) {
                const auto setup = [=](model::Modules& m) {
                    m.ocpcomm1.eltype = eltype;
                    m.ocpcomm1.keywrd = keywrd;
                    m.ocpcomm4.itrace = 1;
                };
                // A second call sees what the first left.
                expect_same(
                    {.setup = setup,
                     .swan =
                         [&](Outputs& out) {
                             for (int call = 0; call < 2; ++call) {
                                 out.add("KEYWIS", keywis_(string.data(), string.size()) != 0);
                                 add_item(out, reference_state());
                             }
                         },
                     .port =
                         [&](model::Modules& m, fortran::Io& io, Outputs& out) {
                             for (int call = 0; call < 2; ++call) {
                                 out.add("KEYWIS", keywis(m, io, string));
                                 add_item(out, m);
                             }
                         }},
                    describe("KEYWIS ('", string, "') with ELTYPE ", eltype, ", KEYWRD '", keywrd,
                             "'"));
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
