// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ININTG against the reference: command files read item by item into an
// integer, with integers in each form, naam=value for the right and a wrong
// name, data of other types, empty items, repetitions, the ends of commands
// and lines and the end of the file, for each kont and with the default equal
// to the value or not; and from each kind of item waiting at the first call.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command/inintg.hpp"
#include "scenario.hpp"

extern "C" void inintg_(const char* naam, int* iv, const char* kont, const int* ista,
                        std::size_t naam_len, std::size_t kont_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Inintg : public differential::command::ScenarioTest {
protected:
    // Calls ININTG ('IV', IV, kont, ista) until the end of the file, with IV
    // 99 at first, using each item it leaves and starting a new line at the
    // end of one.
    static Scenario reading(std::string input, const std::string& kont, int ista,
                            std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [kont, ista](Outputs& out) {
                        int iv = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            inintg_("IV", &iv, kont.data(), &ista, 2, kont.size());
                            out.add("IV", iv);
                            if (after_call(out, reference_state())) {
                                break;
                            }
                            change_reference(advance);
                        }
                    },
                .port =
                    [kont, ista](model::Modules& m, fortran::Io& io, Outputs& out) {
                        int iv = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            inintg(m, io, "IV", iv, kont, ista);
                            out.add("IV", iv);
                            if (after_call(out, m)) {
                                break;
                            }
                            advance(m);
                        }
                    }};
    }

    static constexpr int kStart = 99;

private:
    static constexpr int kMaxCalls = 24;

    // Whether to stop reading, at the end of the file.
    static bool after_call(Outputs& out, const model::Modules& m) {
        add_item(out, m);
        return m.ocpcomm1.eltype == "EOF";
    }

    // Uses the item ININTG left, and starts a new line at the end of one, as
    // the commands and NWLINE do in SWAN.
    static void advance(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        if (m.ocpcomm1.karnr > model::Ocpcomm1::lineln) {
            m.ocpcomm1.karnr = 0;
        }
    }
};

TEST_F(Inintg, MatchesReference) {
    const std::string inputs[] = {
        "12 -7 +3 0 007\n",
        "1.5 2e3 'str' ,, 12 abc 4\n",
        "IV=12 iv = -4 IV=1.5 IV='s' X=4 IVX=5 IV=\n",
        "1234567 -123456 -12345\n",
        "",
        "12 &\n 13 ! comment\n\n14; 15 / 16\n",
        "2*7 3*, 8\n",
        "1.2.3 +-5 12x 5.\n",
        "0*5 -2*5\n",
    };
    const char* konts[] = {"REQ", "UNC", "STA", "RQI", "REP", "NSKP", "XYZ", "req"};
    for (const std::string& input : inputs) {
        for (const char* kont : konts) {
            for (const int ista : {kStart, -1}) {
                const auto setup = [](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = 10;
                };
                expect_same(reading(input, kont, ista, setup),
                            describe("ININTG ('IV', IV, '", kont, "', ", ista, ") with ITEST 10"));
            }
        }
        const auto quiet = [](model::Modules& m) { m.ocpcomm1.karnr = 0; };
        expect_same(reading(input, "REQ", -1, quiet), "ININTG ('IV', IV, 'REQ', -1)");
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, "STA", -1, traced),
                    "ININTG ('IV', IV, 'STA', -1) with ITRACE 1");
    }

    // Each kind of item waiting at the first call.
    struct Start {
        const char* eltype;
        const char* eltext;
    };
    const Start starts[] = {{"KEY", "IV"},  {"KEY", "XX"}, {"EOR", ""},   {"INT", "7"},
                            {"REAL", "7."}, {"CHAR", "7"}, {"OTHR", "7"}, {"EMPT", ""},
                            {"EOF", ""},    {"ERR", "7x"}, {"XYZ", "7"}};
    for (const Start& start : starts) {
        for (const char* kont : {"REQ", "REP", "NSKP"}) {
            const auto setup = [start](model::Modules& m) {
                m.ocpcomm1.eltype = start.eltype;
                m.ocpcomm1.eltext = start.eltext;
                m.ocpcomm1.elint = 7;
                m.ocpcomm1.lencst = static_cast<int>(std::string_view(start.eltext).size());
                m.ocpcomm1.karnr = 0;
                m.ocpcomm4.itest = 10;
            };
            expect_same(reading("5\n", kont, -1, setup),
                        describe("ININTG ('IV', IV, '", kont, "', -1) from ELTYPE '", start.eltype,
                                 "', ELTEXT '", start.eltext, "'"));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
