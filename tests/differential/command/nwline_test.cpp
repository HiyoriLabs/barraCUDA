// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NWLINE against the reference: command files read command by command, each
// item used before the next NWLINE, with blank and comment lines, items
// NWLINE stops at and items it reads past, the end of the file, also with
// ITEST 10, which reports it, and starting states with an item waiting or
// not.

#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command/nwline.hpp"
#include "scenario.hpp"

extern "C" void nwline_();

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Nwline : public differential::command::ScenarioTest {
protected:
    // Calls NWLINE until the end of the file, or a STOP keyword, using each
    // item it stops at.
    static Scenario reading(std::string input, std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [](Outputs& out) {
                        for (int call = 0; call < kMaxCalls; ++call) {
                            nwline_();
                            if (after_item(out, reference_state())) {
                                break;
                            }
                            change_reference([](model::Modules& s) { s.ocpcomm1.eltype = "USED"; });
                        }
                    },
                .port =
                    [](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (int call = 0; call < kMaxCalls; ++call) {
                            nwline(m, io);
                            if (after_item(out, m)) {
                                break;
                            }
                            m.ocpcomm1.eltype = "USED";
                        }
                    }};
    }

private:
    static constexpr int kMaxCalls = 30;

    static bool after_item(Outputs& out, const model::Modules& m) {
        add_item(out, m);
        const auto& c1 = m.ocpcomm1;
        return c1.eltype == "EOF" || (c1.eltype == "KEY" && c1.keywrd == "STOP");
    }
};

TEST_F(Nwline, MatchesReference) {
    const std::string inputs[] = {
        "COMPUTE\n",
        "\n\nCOMPUTE\n\n",
        "PROJ 'name' 'nr'\nSET 0.5 level=2\n",
        "$ comment\n  \nCGRID 1 2 $ more\n",
        "a, , b\n",
        "1 2.5 3\n",
        "+ - .\n",
        "COMP; NUM / OUT ! x\n",
        "",
        "\n",
        "a &\n b _\n\n c\n",
        "x",
        std::string(180, 'A') + "\nB\n",
        "A" + std::string(179, ' ') + "\nB\n",
        "COMPUTE\r\nOUT\r\n",
        "'unclosed\n2*7 3*\n",
    };
    for (const std::string& input : inputs) {
        for (const std::pair<int, int>& levels : {std::pair{0, 0}, std::pair{-11, 1}}) {
            const auto setup = [levels](model::Modules& m) {
                m.ocpcomm4.itest = levels.first;
                m.ocpcomm4.itrace = levels.second;
            };
            expect_same(reading(input, setup),
                        describe("NWLINE with ITEST ", levels.first, ", ITRACE ", levels.second));
        }
    }

    // LEESEL's test output, up to a STOP before the end of the file.
    for (const std::string_view input : {"COMPUTE\nSTOP\n", "\n1 2\n\nSTOP\n", "a $b\nSTOP"}) {
        const auto setup = [](model::Modules& m) { m.ocpcomm4.itest = 120; };
        expect_same(reading(std::string(input), setup), "NWLINE with ITEST 120");
    }

    // The end of the file at ITEST 10, which NWLINE reports with the name of
    // the command file.
    for (const std::string_view input : {"COMPUTE\n", "a $b\n\n"}) {
        const auto setup = [](model::Modules& m) { m.ocpcomm4.itest = 10; };
        expect_same(reading(std::string(input), setup), "NWLINE to the end, ITEST 10");
    }

    // An item waiting, or not, at the first call.
    struct Start {
        const char* eltype;
        const char* keywrd;
        int karnr;
    };
    const Start starts[] = {{"EOR", "", 181}, {"KEY", "COMPUTE", 181}, {"KEY", "", 181},
                            {"EMPT", "", 5},  {"OTHR", "", 181},       {"CHAR", "", 181},
                            {"INT", "", 181}, {"REAL", "", 181},       {"EOF", "", 181},
                            {"USED", "", 0}};
    for (const Start& start : starts) {
        for (const std::string_view input : {"COMPUTE\n", "\nOUT 1\n"}) {
            const auto setup = [start](model::Modules& m) {
                m.ocpcomm1.eltype = start.eltype;
                m.ocpcomm1.keywrd = start.keywrd;
                m.ocpcomm1.karnr = start.karnr;
            };
            expect_same(reading(std::string(input), setup),
                        describe("NWLINE from ELTYPE '", start.eltype, "', KEYWRD '", start.keywrd,
                                 "', KARNR ", start.karnr));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
