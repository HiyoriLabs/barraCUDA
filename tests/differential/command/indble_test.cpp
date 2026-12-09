// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INDBLE against the reference: command files read item by item into a
// double, with integers and reals in each form, values beyond single
// precision, naam=value for the right and a wrong name, data of other types,
// empty items, repetitions, the ends of commands and lines and the end of the
// file, for each kont and with the default equal to the value or not; and
// from each kind of item waiting at the first call.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command/indble.hpp"
#include "scenario.hpp"

extern "C" void indble_(const char* naam, double* r, const char* kont, const double* rsta,
                        std::size_t naam_len, std::size_t kont_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Indble : public differential::command::ScenarioTest {
protected:
    // Calls INDBLE ('R', R, kont, rsta) until the end of the file, with R 99
    // at first, using each item it leaves and starting a new line at the end
    // of one.
    static Scenario reading(std::string input, const std::string& kont, double rsta,
                            std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [kont, rsta](Outputs& out) {
                        double r = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            indble_("R", &r, kont.data(), &rsta, 1, kont.size());
                            out.add("R", r);
                            if (after_call(out, reference_state())) {
                                break;
                            }
                            change_reference(advance);
                        }
                    },
                .port =
                    [kont, rsta](model::Modules& m, fortran::Io& io, Outputs& out) {
                        double r = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            indble(m, io, "R", r, kont, rsta);
                            out.add("R", r);
                            if (after_call(out, m)) {
                                break;
                            }
                            advance(m);
                        }
                    }};
    }

    static constexpr double kStart = 99.;

private:
    static constexpr int kMaxCalls = 24;

    // Whether to stop reading, at the end of the file.
    static bool after_call(Outputs& out, const model::Modules& m) {
        add_item(out, m);
        return m.ocpcomm1.eltype == "EOF";
    }

    // Uses the item INDBLE left, and starts a new line at the end of one, as
    // the commands and NWLINE do in SWAN.
    static void advance(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        if (m.ocpcomm1.karnr > model::Ocpcomm1::lineln) {
            m.ocpcomm1.karnr = 0;
        }
    }
};

TEST_F(Indble, MatchesReference) {
    const std::string inputs[] = {
        "12 -7 +3 0 1.5 -2.5e3 1D2 .5 5. 1e-3 2E+2 -.25d-1\n",
        "'str' ,, abc 1.2.3 +-5 12x 4\n",
        "R=12 r = -4.5 R='s' X=4 RX=5 R=abc R=\n",
        "",
        "1.5 &\n 2.5 ! comment\n\n3; 4 / 5\n",
        "2*7.5 3*, 8\n",
        "1e40 -1e-50 1.23456789e8 0.1\n",
        "99 99.0 99.000001 99.01\n",
    };
    const char* konts[] = {"REQ", "UNC", "STA", "RQI", "REP", "NSKP"};
    const std::pair<double, const char*> defaults[] = {{kStart, "99"}, {-1.5, "-1.5"}};
    for (const std::string& input : inputs) {
        for (const char* kont : konts) {
            for (const auto& [rsta, label] : defaults) {
                const auto setup = [](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = 10;
                };
                expect_same(reading(input, kont, rsta, setup),
                            describe("INDBLE ('R', R, '", kont, "', ", label, ") with ITEST 10"));
            }
        }
        const auto quiet = [](model::Modules& m) { m.ocpcomm1.karnr = 0; };
        expect_same(reading(input, "REQ", -1.5, quiet), "INDBLE ('R', R, 'REQ', -1.5)");
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, "STA", -1.5, traced),
                    "INDBLE ('R', R, 'STA', -1.5) with ITRACE 1");
    }

    // Each kind of item waiting at the first call.
    struct Start {
        const char* eltype;
        const char* eltext;
    };
    const Start starts[] = {{"KEY", "R"},    {"KEY", "XX"}, {"EOR", ""},   {"INT", "7"},
                            {"REAL", "7.5"}, {"CHAR", "7"}, {"OTHR", "7"}, {"EMPT", ""},
                            {"EOF", ""},     {"ERR", "7x"}, {"XYZ", "7"}};
    for (const Start& start : starts) {
        for (const char* kont : {"REQ", "REP", "NSKP"}) {
            const auto setup = [start](model::Modules& m) {
                m.ocpcomm1.eltype = start.eltype;
                m.ocpcomm1.eltext = start.eltext;
                m.ocpcomm1.elint = 7;
                m.ocpcomm1.elreal = 7.5;
                m.ocpcomm1.lencst = static_cast<int>(std::string_view(start.eltext).size());
                m.ocpcomm1.karnr = 0;
                m.ocpcomm4.itest = 10;
            };
            expect_same(reading("5\n", kont, -1.5, setup),
                        describe("INDBLE ('R', R, '", kont, "', -1.5) from ELTYPE '", start.eltype,
                                 "', ELTEXT '", start.eltext, "'"));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
