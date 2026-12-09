// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTRETI against the reference: strings in each coding, read in turn so the
// first makes the reference day and the rest count from it, with times
// either side of it, across leap days and centuries, far enough away to
// round, and with a wrong month name, which DTSTTI reports and reads as
// month 0. SWAN leaves the time undefined for unreadable strings and wrong
// options, so the tests leave them out.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "command/dtreti.hpp"
#include "scenario.hpp"

extern "C" void dtreti_(const char* tstrng, const int* iopt, double* timesc,
                        std::size_t tstrng_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::Scenario;

struct Call {
    int iopt;
    std::string tstrng;
};

class Dtreti : public differential::command::ScenarioTest {
protected:
    // DTRETI of each string in turn, with TIMESC -1 at each call.
    static Scenario timing(const std::vector<Call>& calls) {
        return {.swan =
                    [calls](Outputs& out) {
                        for (const Call& call : calls) {
                            double timesc = -1.;
                            dtreti_(call.tstrng.data(), &call.iopt, &timesc, call.tstrng.size());
                            out.add("TIMESC", timesc);
                        }
                    },
                .port =
                    [calls](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (const Call& call : calls) {
                            double timesc = -1.;
                            dtreti(m, io, call.tstrng, call.iopt, timesc);
                            out.add("TIMESC", timesc);
                        }
                    }};
    }
};

TEST_F(Dtreti, MatchesReference) {
    expect_same(timing({{1, "19870530.153000"},
                        {1, "19870530.153001"},
                        {1, "19870531.000000"},
                        {1, "19870529.235959"},
                        {1, "20000229.235959"},
                        {1, "20000301.000000"},
                        {1, "19000228.120000"},
                        {1, "19000301.120000"},
                        {1, "21001231.235959"},
                        {1, "00010101.000000"},
                        {1, "99991231.235959"},
                        {1, "1987053"},
                        {1, ""}}),
                "DTRETI in coding 1");
    expect_same(timing({{2, "30-May-87 15:30:00"},
                        {2, "30-may-87 15:30:01"},
                        {2, "01-JAN-29 00:00:00"},
                        {2, "31-Dec-30 23:59:59"},
                        {2, "30-Mai-87 15:30:00"},
                        {2, "29-Feb-00 12:00:00"}}),
                "DTRETI in coding 2");
    expect_same(timing({{3, "05/30/87 15:30:00"},
                        {3, "12/31/29 23:59:59"},
                        {3, "01/01/30 00:00:00"},
                        {3, "05/30/87"}}),
                "DTRETI in coding 3");
    expect_same(timing({{4, "15:30:00"}, {4, "23:59:59"}, {4, "00:00:00"}, {4, "99:99:99"}}),
                "DTRETI in coding 4");
    expect_same(timing({{5, "87/05/30 15:30:00"},
                        {5, "29/12/31 23:59:59"},
                        {5, "30/01/01 00:00:00"},
                        {5, "87/05/31"}}),
                "DTRETI in coding 5");
    expect_same(timing({{6, "8705301530"}, {6, "2902282359"}, {6, "3001010000"}, {6, "87053015"}}),
                "DTRETI in coding 6");
    // One time in each coding, from a reference day read in each.
    const std::vector<Call> each = {{1, "20260115.061530"},   {2, "15-Jan-26 06:15:30"},
                                    {3, "01/15/26 06:15:30"}, {4, "06:15:30"},
                                    {5, "26/01/15 06:15:30"}, {6, "2601150615"}};
    for (const Call& first : each) {
        std::vector<Call> calls = {first};
        calls.insert(calls.end(), each.begin(), each.end());
        expect_same(timing(calls), describe("DTRETI in each coding from coding ", first.iopt));
    }
}

}  // namespace
}  // namespace barracuda::swan
