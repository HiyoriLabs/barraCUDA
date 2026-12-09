// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RDINIT against the reference: the reader's state after RDINIT, from a
// state in which an item was read, with and without the trace.

#include <gtest/gtest.h>

#include "command/rdinit.hpp"
#include "scenario.hpp"

extern "C" void rdinit_();

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Rdinit : public differential::command::ScenarioTest {};

TEST_F(Rdinit, MatchesReference) {
    for (const int itrace : {0, 1}) {
        const auto setup = [=](model::Modules& m) {
            m.ocpcomm1.kar = "x";
            m.ocpcomm1.karnr = 5;
            m.ocpcomm1.eltype = "KEY";
            m.ocpcomm1.blank = "abcd";
            m.ocpcomm4.itrace = itrace;
        };
        // The trace counts entries, so it shows in the second and third
        // calls only up to ITRACE.
        expect_same({.setup = setup,
                     .swan =
                         [](Outputs& out) {
                             for (int call = 0; call < 3; ++call) {
                                 rdinit_();
                                 add_item(out, reference_state());
                                 out.add("BLANK", reference_state().ocpcomm1.blank);
                             }
                         },
                     .port =
                         [](model::Modules& m, fortran::Io& io, Outputs& out) {
                             for (int call = 0; call < 3; ++call) {
                                 rdinit(m, io);
                                 add_item(out, m);
                                 out.add("BLANK", m.ocpcomm1.blank);
                             }
                         }},
                    describe("RDINIT with ITRACE ", itrace));
    }
}

}  // namespace
}  // namespace barracuda::swan
