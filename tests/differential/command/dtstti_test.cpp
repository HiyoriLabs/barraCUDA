// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTSTTI against the reference: strings in each coding, with two-digit
// years either side of the century jump, month names in any case and wrong
// ones, fields that are blank, signed or cut short by the end of the string,
// trailing text, and strings an integer field cannot read, which leave the
// elements after the bad field as they were; and wrong options. Each call
// starts from an array of distinct values, so the elements DTSTTI does not
// set show.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "command/dtstti.hpp"
#include "scenario.hpp"

extern "C" void dtstti_(const int* iopt, const char* timstr, int* dttime, std::size_t timstr_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::Scenario;

using Time = std::array<int, 6>;

class Dtstti : public differential::command::ScenarioTest {
protected:
    // DTSTTI (iopt, each string, DTTIME) in turn.
    static Scenario reading(int iopt, const std::vector<std::string>& strings, int itrace = 0) {
        return {.setup = [itrace](model::Modules& m) { m.ocpcomm4.itrace = itrace; },
                .swan =
                    [iopt, strings](Outputs& out) {
                        for (const std::string& timstr : strings) {
                            Time dttime = kUnset;
                            dtstti_(&iopt, timstr.data(), dttime.data(), timstr.size());
                            record(out, dttime);
                        }
                    },
                .port =
                    [iopt, strings](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (const std::string& timstr : strings) {
                            Time dttime = kUnset;
                            dtstti(m, io, iopt, timstr, dttime);
                            record(out, dttime);
                        }
                    }};
    }

private:
    static constexpr Time kUnset = {-11, -22, -33, -44, -55, -66};

    static void record(Outputs& out, const Time& dttime) {
        out.add("DTTIME", describe(dttime[0], " ", dttime[1], " ", dttime[2], " ", dttime[3], " ",
                                   dttime[4], " ", dttime[5]));
    }
};

TEST_F(Dtstti, MatchesReference) {
    const std::vector<std::string> iso = {
        "19870530.153000",     "20000229.235959", "19870530T153000",
        "19870530.153000 UTC", "1987053",         "",
        "    0530.153000",     "+987+5+3.+1+2+3", "1987 5 30 15 3 0",
        "19870530.15x000",     "abcd0530.153000", "1987-5-30.15:30:00",
        "99999999.999999"};
    expect_same(reading(1, iso), "DTSTTI in coding 1");

    const std::vector<std::string> names = {"30-May-87 15:30:00",
                                            "30-may-87 15:30:00",
                                            "01-JAN-29 00:00:00",
                                            "31-dEc-30 23:59:59",
                                            "29-Feb-00 12:00:00",
                                            "30-Mai-87 15:30:00",
                                            "30-Ma",
                                            "30-May-87",
                                            "",
                                            "3x-May-87 15:30:00",
                                            "30-May-8x 15:30:00",
                                            "30-May-87 15:30:0x",
                                            "30 Sep 87.15.30.00",
                                            "-1-Oct--1 -1:-1:-1",
                                            "30-May-87 15:30:00 and more"};
    expect_same(reading(2, names), "DTSTTI in coding 2");
    expect_same(reading(2, {"30-may-87 15:30:00", "30-Mai-87 15:30:00"}, 1),
                "DTSTTI in coding 2 with ITRACE 1");

    const std::vector<std::string> american = {
        "05/30/87 15:30:00", "12/31/29 23:59:59", "01/01/30 00:00:00", " 5/30/87 15:30:00",
        "05/30/87",          "5/30/87",           "05/30/-1 00:00:00", "",
        "05/30/87 15:3x:00", "99/99/99 99:99:99"};
    expect_same(reading(3, american), "DTSTTI in coding 3");

    const std::vector<std::string> clock = {
        "15:30:00", "23:59", "1:2:3", "", "ab:cd:ef", "00:00:00", " 7: 8: 9 and more"};
    expect_same(reading(4, clock), "DTSTTI in coding 4");

    const std::vector<std::string> year_first = {"87/05/30 15:30:00",
                                                 "29/12/31 23:59:59",
                                                 "30/01/01 00:00:00",
                                                 "-1/-1/-1 -1:-1:-1",
                                                 "87/05/30",
                                                 "87/05/3x 15:30:00",
                                                 ""};
    expect_same(reading(5, year_first), "DTSTTI in coding 5");

    const std::vector<std::string> wam = {"8705301530", "2902282359", "3001010000",
                                          "87053015",   "870530153x", "8705301530 and more",
                                          "",           "x705301530"};
    expect_same(reading(6, wam), "DTSTTI in coding 6");

    for (const int iopt : {0, 7, -1}) {
        expect_same(reading(iopt, {"19870530.153000"}), describe("DTSTTI in coding ", iopt));
    }
}

}  // namespace
}  // namespace barracuda::swan
