// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INITVD against the reference: command files read interval by interval,
// each value with or without a unit (DAY, HR, MIN or SEC, abbreviated, on
// the same line, a continuation line or the next), with a wrong unit,
// naam=value, data of other types, the ends of lines and the end of the
// file, for each kont that always defines the value, with the default equal
// to the value or not, IGNORE's test output and the trace.
//
// Not covered: kont 'UNC' and 'RQI', for which SWAN reads its undefined
// local RI when no value is found.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <utility>

#include "command/initvd.hpp"
#include "scenario.hpp"

extern "C" void initvd_(const char* name, double* rvar, const char* kont, const double* rsta,
                        std::size_t name_len, std::size_t kont_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Initvd : public differential::command::ScenarioTest {
protected:
    // Calls INITVD ('DELT', RVAR, kont, rsta) until the end of the file, with
    // RVAR 99 at first, using each item it leaves and starting a new line at
    // the end of one.
    static Scenario reading(std::string input, const std::string& kont, double rsta,
                            std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [kont, rsta](Outputs& out) {
                        double rvar = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            initvd_("DELT", &rvar, kont.data(), &rsta, 4, kont.size());
                            out.add("RVAR", rvar);
                            if (after_call(out, reference_state())) {
                                break;
                            }
                            change_reference(advance);
                        }
                    },
                .port =
                    [kont, rsta](model::Modules& m, fortran::Io& io, Outputs& out) {
                        double rvar = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            initvd(m, io, "DELT", rvar, kont, rsta);
                            out.add("RVAR", rvar);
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

    // Uses the item INITVD left, and starts a new line at the end of one, as
    // the commands and NWLINE do in SWAN.
    static void advance(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        if (m.ocpcomm1.karnr > model::Ocpcomm1::lineln) {
            m.ocpcomm1.karnr = 0;
        }
    }
};

TEST_F(Initvd, MatchesReference) {
    const std::string inputs[] = {
        "10 DAY 10 HR 10 MIN 10 SEC 10 xyz 10\n",
        "1.5 da; 2 hr / 3 mi\n",
        "DELT=2 HR DELT=0.5 d delt = 3\n",
        "'s' HR 12x\n",
        "\n\n10\n",
        "",
        "86400 SEC 1e10 DAY 0.1 HR 7 S\n",
        "10 &\n DAY\n",
        "10\nDAY\n",
    };
    const char* konts[] = {"REQ", "STA", "REP", "NSKP"};
    const std::pair<double, const char*> defaults[] = {{0., "0"}, {10., "10"}};
    for (const std::string& input : inputs) {
        for (const char* kont : konts) {
            for (const auto& [rsta, label] : defaults) {
                const auto setup = [](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = 10;
                };
                expect_same(
                    reading(input, kont, rsta, setup),
                    describe("INITVD ('DELT', RVAR, '", kont, "', ", label, ") with ITEST 10"));
            }
        }
        const auto ignoring = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itest = 60;
        };
        expect_same(reading(input, "STA", 0., ignoring),
                    "INITVD ('DELT', RVAR, 'STA', 0) with ITEST 60");
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, "REQ", 0., traced),
                    "INITVD ('DELT', RVAR, 'REQ', 0) with ITRACE 1");
    }
}

}  // namespace
}  // namespace barracuda::swan
