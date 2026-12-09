// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSYNC against the reference: with and without LTRACE, with ITRACE 0, 1
// and 2, so that STRACE stops tracing after ITRACE calls, and with and
// without IAMMASTER, which decides whether STRACE also writes to SCREEN.

#include <gtest/gtest.h>

#include "command/swsync.hpp"
#include "scenario.hpp"

extern "C" void swsync_();

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;

class Swsync : public differential::command::ScenarioTest {};

TEST_F(Swsync, MatchesReference) {
    for (const bool ltrace : {false, true}) {
        for (const int itrace : {0, 1, 2}) {
            for (const bool iammaster : {false, true}) {
                const auto setup = [=](model::Modules& m) {
                    m.ocpcomm4.ltrace = ltrace;
                    m.ocpcomm4.itrace = itrace;
                    m.m_parall.iammaster = iammaster;
                };
                // Three calls: with ITRACE 1, STRACE skips the third.
                expect_same({.setup = setup,
                             .swan =
                                 [](Outputs&) {
                                     for (int call = 1; call <= 3; ++call) {
                                         swsync_();
                                     }
                                 },
                             .port =
                                 [](model::Modules& m, fortran::Io& io, Outputs&) {
                                     for (int call = 1; call <= 3; ++call) {
                                         swsync(m, io);
                                     }
                                 }},
                            describe("SWSYNC with LTRACE ", ltrace ? 'T' : 'F', ", ITRACE ", itrace,
                                     " and IAMMASTER ", iammaster ? 'T' : 'F'));
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
