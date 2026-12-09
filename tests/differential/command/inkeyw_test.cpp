// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INKEYW against the reference: command files read keyword by keyword, with
// data, empty items, the ends of commands and the end of the file where a
// keyword is expected, for required keywords and for defaults of each
// length, from each kind of item waiting at the first call, with INKEYW's
// test output and the trace.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <utility>

#include "command/inkeyw.hpp"
#include "scenario.hpp"

extern "C" void inkeyw_(const char* kont, const char* csta, std::size_t kont_len,
                        std::size_t csta_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Inkeyw : public differential::command::ScenarioTest {
protected:
    // Calls INKEYW until the end of the file, using each keyword it reads,
    // and starting a new line at the end of one, as NWLINE does in SWAN.
    static Scenario reading(std::string input, const std::string& kont, const std::string& csta,
                            std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [kont, csta](Outputs& out) {
                        bool next_line = false;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            if (next_line) {
                                change_reference([](model::Modules& s) { s.ocpcomm1.karnr = 0; });
                            }
                            inkeyw_(kont.data(), csta.data(), kont.size(), csta.size());
                            if (after_keyword(out, reference_state(), next_line)) {
                                break;
                            }
                            change_reference([](model::Modules& s) { use(s); });
                        }
                    },
                .port =
                    [kont, csta](model::Modules& m, fortran::Io& io, Outputs& out) {
                        bool next_line = false;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            if (next_line) {
                                m.ocpcomm1.karnr = 0;
                            }
                            inkeyw(m, io, kont, csta);
                            if (after_keyword(out, m, next_line)) {
                                break;
                            }
                            use(m);
                        }
                    }};
    }

private:
    static constexpr int kMaxCalls = 20;

    // Whether to stop reading, after the end of the file.
    static bool after_keyword(Outputs& out, const model::Modules& m, bool& next_line) {
        add_item(out, m);
        next_line = m.ocpcomm1.eltype == "EOR" && m.ocpcomm1.karnr > model::Ocpcomm1::lineln;
        return m.ocpcomm1.eltype == "EOF";
    }

    // A keyword read is used, as KEYWIS does when it matches.
    static void use(model::Modules& m) {
        if (m.ocpcomm1.eltype == "KEY") {
            m.ocpcomm1.eltype = "USED";
        }
    }
};

TEST_F(Inkeyw, MatchesReference) {
    const std::string inputs[] = {
        "COMPUTE\n",
        "  compute stationary\n",
        "12 COMPUTE\n",
        "1.5 'str' + COMPUTE\n",
        ",,COMP\n",
        "\nCOMPUTE\n",
        "",
        "3*\nX\n",
        "a; b / c\n",
        "$ only a comment\n",
        "'unclosed\n",
    };
    const std::pair<const char*, const char*> requests[] = {
        {"REQ", " "}, {"STA", "XXXX"}, {"NSKP", "LONGKEYWORD"}, {"STA ", "ABCDEFGH"}, {"sta", ""},
    };
    for (const std::string& input : inputs) {
        for (const auto& [kont, csta] : requests) {
            for (const int itest : {0, 10}) {
                const auto setup = [itest](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = itest;
                };
                expect_same(reading(input, kont, csta, setup),
                            describe("INKEYW ('", kont, "', '", csta, "') with ITEST ", itest));
            }
        }
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, "REQ", " ", traced), "INKEYW ('REQ', ' ') with ITRACE 1");
    }

    // Each kind of item waiting at the first call.
    struct Start {
        const char* eltype;
        const char* keywrd;
    };
    const Start starts[] = {{"KEY", ""},  {"KEY", "COMPUTE"}, {"EOR", ""}, {"INT", ""},
                            {"EMPT", ""}, {"EOF", ""},        {"ERR", ""}, {"OTHR", ""}};
    for (const Start& start : starts) {
        for (const auto& [kont, csta] : {std::pair{"REQ", " "}, std::pair{"STA", "XXXX"}}) {
            const auto setup = [start](model::Modules& m) {
                m.ocpcomm1.eltype = start.eltype;
                m.ocpcomm1.keywrd = start.keywrd;
                m.ocpcomm1.eltext = "12";
                m.ocpcomm1.karnr = 0;
                m.ocpcomm4.itest = 10;
            };
            expect_same(reading("COMPUTE\n", kont, csta, setup),
                        describe("INKEYW ('", kont, "', '", csta, "') from ELTYPE '", start.eltype,
                                 "', KEYWRD '", start.keywrd, "'"));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
