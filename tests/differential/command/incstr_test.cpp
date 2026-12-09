// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INCSTR against the reference: command files read item by item into strings
// of two lengths, with strings that fit and that are too long, empty strings
// and quotes, naam=value for the right and a wrong name, data of other
// types, empty items, repetitions, the ends of commands and lines and the end
// of the file, for each kont and with defaults shorter and longer than the
// string; and from each kind of item waiting at the first call.
//
// 'RQI' is only given a default at least as long as the string: with a
// shorter one, SWAN compares the string with bytes past the default's end.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "command/incstr.hpp"
#include "scenario.hpp"

extern "C" void incstr_(const char* naam, char* c, const char* kont, const char* csta,
                        std::size_t naam_len, std::size_t c_len, std::size_t kont_len,
                        std::size_t csta_len);

namespace barracuda::swan {
namespace {

using differential::command::add_item;
using differential::command::change_reference;
using differential::command::describe;
using differential::command::Outputs;
using differential::command::reference_state;
using differential::command::Scenario;

class Incstr : public differential::command::ScenarioTest {
protected:
    // Calls INCSTR ('NAME', C, kont, csta) until the end of the file, with C
    // start at first, using each item it leaves and starting a new line at
    // the end of one.
    static Scenario reading(std::string input, const std::string& start, const std::string& kont,
                            const std::string& csta, std::function<void(model::Modules&)> setup) {
        return {.input = std::move(input),
                .setup = std::move(setup),
                .swan =
                    [start, kont, csta](Outputs& out) {
                        std::string c = start;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            incstr_("NAME", c.data(), kont.data(), csta.data(), 4, c.size(),
                                    kont.size(), csta.size());
                            out.add("C", c);
                            if (after_call(out, reference_state())) {
                                break;
                            }
                            change_reference(advance);
                        }
                    },
                .port =
                    [start, kont, csta](model::Modules& m, fortran::Io& io, Outputs& out) {
                        std::string c = start;
                        for (int call = 0; call < kMaxCalls; ++call) {
                            incstr(m, io, "NAME", std::span<char>(c), kont, csta);
                            out.add("C", c);
                            if (after_call(out, m)) {
                                break;
                            }
                            advance(m);
                        }
                    }};
    }

private:
    static constexpr int kMaxCalls = 24;

    // Whether to stop reading, at the end of the file.
    static bool after_call(Outputs& out, const model::Modules& m) {
        add_item(out, m);
        return m.ocpcomm1.eltype == "EOF";
    }

    // Uses the item INCSTR left, and starts a new line at the end of one, as
    // the commands and NWLINE do in SWAN.
    static void advance(model::Modules& m) {
        m.ocpcomm1.eltype = "USED";
        if (m.ocpcomm1.karnr > model::Ocpcomm1::lineln) {
            m.ocpcomm1.karnr = 0;
        }
    }
};

TEST_F(Incstr, MatchesReference) {
    const std::string inputs[] = {
        "'abc' 'a much longer string' '' 'it''s' 'abcd'\n",
        "12 1.5 abc ,, 'ok'\n",
        "NAME='abc' name = 'xyz' NAME=12 NAME= X='q' NAMES 'r' NAME=\n",
        "",
        "'abc' &\n 'def' ! comment\n\n'g'; 'h' / 'i'\n",
        "2*'rep' 'unclosed\n",
        "+-1 1.2.3 abc\n",
    };
    const char* konts[] = {"REQ", "UNC", "STA", "RQI", "REP", "NSKP"};
    const std::string cstas[] = {"default-value", "dflt"};
    for (const std::string& input : inputs) {
        for (const std::size_t length : {std::size_t{4}, std::size_t{12}}) {
            for (const std::string& csta : cstas) {
                // C starts as the default, as SWAN's callers often have it.
                std::string start = csta.substr(0, length);
                start.resize(length, ' ');
                for (const char* kont : konts) {
                    if (std::string_view(kont) == "RQI" && csta.size() < length) {
                        continue;
                    }
                    const auto setup = [](model::Modules& m) {
                        m.ocpcomm1.karnr = 0;
                        m.ocpcomm4.itest = 10;
                    };
                    expect_same(reading(input, start, kont, csta, setup),
                                describe("INCSTR ('NAME', C*", static_cast<int>(length), ", '",
                                         kont, "', '", csta, "') with ITEST 10"));
                }
            }
        }
        const auto quiet = [](model::Modules& m) { m.ocpcomm1.karnr = 0; };
        expect_same(reading(input, "other", "RQI", "default-value", quiet),
                    "INCSTR ('NAME', 'other', 'RQI', 'default-value')");
        const auto traced = [](model::Modules& m) {
            m.ocpcomm1.karnr = 0;
            m.ocpcomm4.itrace = 1;
        };
        expect_same(reading(input, "abcd", "STA", "", traced),
                    "INCSTR ('NAME', 'abcd', 'STA', '') with ITRACE 1");
    }

    // Each kind of item waiting at the first call.
    struct Start {
        const char* eltype;
        const char* eltext;
    };
    const Start starts[] = {{"KEY", "NAME"}, {"KEY", "XX"},       {"EOR", ""},   {"INT", "7"},
                            {"REAL", "7."},  {"CHAR", "waiting"}, {"OTHR", "7"}, {"EMPT", ""},
                            {"EOF", ""},     {"ERR", "7x"},       {"XYZ", "7"}};
    for (const Start& start : starts) {
        for (const char* kont : {"REQ", "REP", "NSKP"}) {
            const auto setup = [start](model::Modules& m) {
                m.ocpcomm1.eltype = start.eltype;
                m.ocpcomm1.eltext = start.eltext;
                m.ocpcomm1.lencst = static_cast<int>(std::string_view(start.eltext).size());
                m.ocpcomm1.karnr = 0;
                m.ocpcomm4.itest = 10;
            };
            expect_same(reading("'five'\n", "c-start", kont, "dflt", setup),
                        describe("INCSTR ('NAME', C*7, '", kont, "', 'dflt') from ELTYPE '",
                                 start.eltype, "', ELTEXT '", start.eltext, "'"));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
