// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INREAL against the reference: command files read item by item into a
// real, with values that round in single precision and values beyond its
// range, naam=value, data of other types, empty items and the end of the
// file, for each kont and with the default equal to the value or not.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>
#include <utility>

#include "command/inreal.hpp"
#include "scenario.hpp"

extern "C" void inreal_(const char* naam, float* r, const char* kont, const float* rsta,
                        std::size_t naam_len, std::size_t kont_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Inreal : public differential::command::ScenarioTest {
protected:
    // Calls INREAL ('R', R, kont, rsta) until the end of the file, with R 99
    // at first, using each item it leaves and starting a new line at the end
    // of one.
    static Scenario reading(std::string input, const std::string& kont, float rsta,
                            std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [kont, rsta](Outputs& out) {
                        float r = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            inreal_("R", &r, kont.data(), &rsta, 1, kont.size());
                            out.add("R", r);
                            if (after_call(out, reference_state())) {
                                break;
                            }
                            change_reference(advance);
                        }
                    },
                .port =
                    [kont, rsta](model::Modules& m, fortran::Io& io, Outputs& out) {
                        float r = kStart;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            inreal(m, io, "R", r, kont, rsta);
                            out.add("R", r);
                            if (after_call(out, m)) {
                                break;
                            }
                            advance(m);
                        }
                    }};
    }

    static constexpr float kStart = 99.F;

private:
    static constexpr int kMaxCalls = 24;

    // Whether to stop reading, at the end of the file.
    static bool after_call(Outputs& out, const model::Modules& m) {
        add_item(out, m);
        return m.ocpcomm1.eltype == "EOF";
    }

    // Uses the item INREAL left, and starts a new line at the end of one, as
    // the commands and NWLINE do in SWAN.
    static void advance(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        if (m.ocpcomm1.karnr > model::Ocpcomm1::lineln) {
            m.ocpcomm1.karnr = 0;
        }
    }
};

TEST_F(Inreal, MatchesReference) {
    const std::string inputs[] = {
        "12 -7 1.5 0.1 1e40 -1e-50 16777217 1.23456789e8 -0.0\n",
        "'str' ,, abc R=2.5 R= X=1\n",
        "",
        "99 99.000001 99.01\n",
    };
    const char* konts[] = {"REQ", "UNC", "STA", "RQI", "REP", "NSKP"};
    const std::pair<float, const char*> defaults[] = {{kStart, "99"}, {-1.5F, "-1.5"}};
    for (const std::string& input : inputs) {
        for (const char* kont : konts) {
            for (const auto& [rsta, label] : defaults) {
                const auto setup = [](model::Modules& m) {
                    m.ocpcomm1.karnr = 0;
                    m.ocpcomm4.itest = 10;
                };
                expect_same(reading(input, kont, rsta, setup),
                            describe("INREAL ('R', R, '", kont, "', ", label, ") with ITEST 10"));
            }
        }
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, "STA", -1.5F, traced),
                    "INREAL ('R', R, 'STA', -1.5) with ITRACE 1");
    }
}

}  // namespace
}  // namespace barracuda::swan
