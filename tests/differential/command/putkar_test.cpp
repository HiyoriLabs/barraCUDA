// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PUTKAR against the reference: characters stored one after another, with
// and without the trace, and a position past the end of the string, which
// SWAN reports as an error.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "command/putkar.hpp"
#include "scenario.hpp"

extern "C" void putkar_(char* ltext, const char* karr, int* jkar, std::size_t ltext_len,
                        std::size_t karr_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;

class Putkar : public differential::command::ScenarioTest {};

// LTEXT is the first len characters of a longer buffer, so the reference's
// store past the end of LTEXT stays inside the buffer. Only LTEXT itself is
// compared.
constexpr std::size_t kBuffer = 16;

TEST_F(Putkar, MatchesReference) {
    struct Case {
        std::size_t len;
        int jkar;
        int calls;
    };
    const Case cases[] = {{10, 1, 3},  {10, 5, 2}, {10, 9, 2}, {10, 10, 1},
                          {10, 10, 3}, {1, 1, 1},  {1, 1, 2},  {0, 1, 1}};
    const std::string_view karrs = "xY;'";
    for (const Case& c : cases) {
        for (const int itrace : {0, 2}) {
            for (const int maxerr : {1, 2}) {
                const auto setup = [=](model::Modules& m) {
                    m.ocpcomm4.itrace = itrace;
                    m.ocpcomm4.maxerr = maxerr;
                    m.ocpcomm1.lencst = -7;
                };
                const auto record = [&](Outputs& out, std::string_view ltext, int jkar,
                                        int lencst) {
                    out.add("LTEXT", ltext);
                    out.add("JKAR", jkar);
                    out.add("LENCST", lencst);
                };
                expect_same(
                    {.setup = setup,
                     .swan =
                         [&](Outputs& out) {
                             std::array<char, kBuffer> buffer{};
                             buffer.fill('-');
                             int jkar = c.jkar;
                             for (int call = 0; call < c.calls; ++call) {
                                 const char karr = karrs[static_cast<std::size_t>(call) % 4];
                                 putkar_(buffer.data(), &karr, &jkar, c.len, 1);
                                 record(out, {buffer.data(), c.len}, jkar,
                                        reference_state().ocpcomm1.lencst);
                             }
                         },
                     .port =
                         [&](model::Modules& m, fortran::Io& io, Outputs& out) {
                             std::array<char, kBuffer> buffer{};
                             buffer.fill('-');
                             int jkar = c.jkar;
                             for (int call = 0; call < c.calls; ++call) {
                                 const char karr = karrs[static_cast<std::size_t>(call) % 4];
                                 putkar(m, io, std::span<char>(buffer.data(), c.len), karr, jkar);
                                 record(out, {buffer.data(), c.len}, jkar, m.ocpcomm1.lencst);
                             }
                         }},
                    describe("PUTKAR into ", static_cast<int>(c.len), " characters from JKAR ",
                             c.jkar, ", ", c.calls, " calls, ITRACE ", itrace, ", MAXERR ",
                             maxerr));
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
