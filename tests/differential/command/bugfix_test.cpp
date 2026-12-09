// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BUGFIX against the reference: versions with blanks before, within and
// after them, a blank version, one that ends one short of VERTXT's length,
// and letters, a blank and a control character to append. SWAN stores past
// the end of VERTXT when its last character is not blank, so the tests
// leave that out.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>

#include "command/bugfix.hpp"
#include "scenario.hpp"

extern "C" void bugfix_(const char* fixabc, std::size_t fixabc_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Bugfix : public differential::command::ScenarioTest {};

TEST_F(Bugfix, MatchesReference) {
    // Up to 19 characters: VERTXT holds 20.
    const std::string versions[] = {
        "41.51", "41.51A", "", "   41.51", "4 1. 5", "abcdefghijklmnopqrs", "a                 b"};
    for (const std::string& version : versions) {
        for (const char fixabc : {'A', 'z', ' ', '\x01'}) {
            expect_same({.setup = [&version](model::Modules& m) { m.ocpcomm2.vertxt = version; },
                         .swan =
                             [fixabc](Outputs& out) {
                                 bugfix_(&fixabc, 1);
                                 out.add("VERTXT", reference_state().ocpcomm2.vertxt);
                             },
                         .port =
                             [fixabc](model::Modules& m, fortran::Io&, Outputs& out) {
                                 bugfix(m, fixabc);
                                 out.add("VERTXT", m.ocpcomm2.vertxt);
                             }},
                        describe("BUGFIX ('", fixabc, "') on '", version, "'"));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
