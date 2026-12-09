// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WRNKEY against the reference: the message for each keyword, below and
// above MAXERR, with the trace.

#include <gtest/gtest.h>

#include "command/wrnkey.hpp"
#include "scenario.hpp"

extern "C" void wrnkey_();

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Wrnkey : public differential::command::ScenarioTest {};

TEST_F(Wrnkey, MatchesReference) {
    // nullptr leaves KEYWRD as the model starts it, NUL bytes.
    for (const char* keywrd : {"COMPUTE", "", "LONGKEYW", static_cast<const char*>(nullptr)}) {
        for (const char* eltype : {"KEY", "EOR"}) {
            for (const int maxerr : {1, 2}) {
                for (const int itrace : {0, 1}) {
                    const auto setup = [=](model::Modules& m) {
                        if (keywrd != nullptr) {
                            m.ocpcomm1.keywrd = keywrd;
                        }
                        m.ocpcomm1.eltype = eltype;
                        m.ocpcomm4.maxerr = maxerr;
                        m.ocpcomm4.itrace = itrace;
                    };
                    expect_same(
                        {.setup = setup,
                         .swan =
                             [](Outputs& out) {
                                 for (int call = 0; call < 2; ++call) {
                                     wrnkey_();
                                     add_item(out, reference_state());
                                 }
                             },
                         .port =
                             [](model::Modules& m, fortran::Io& io, Outputs& out) {
                                 for (int call = 0; call < 2; ++call) {
                                     wrnkey(m, io);
                                     add_item(out, m);
                                 }
                             }},
                        describe("WRNKEY with KEYWRD '", keywrd != nullptr ? keywrd : "<NUL>",
                                 "', ELTYPE ", eltype, ", MAXERR ", maxerr, ", ITRACE ", itrace));
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
