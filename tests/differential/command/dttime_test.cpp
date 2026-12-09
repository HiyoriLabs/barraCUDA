// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTTIME against the reference: times in each month of leap and common
// years, at the turn of centuries and around the year 0; days, hours,
// minutes and seconds beyond their ranges; months 0 and below, and above 12,
// which PRINT reports, with numbers too wide for their fields; and times far
// from the reference day, where the single-precision sum rounds. The first
// call of each scenario makes its day the reference day.

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <vector>

#include "command/dttime.hpp"
#include "scenario.hpp"

extern "C" float dttime_(const int* inttim);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::Scenario;

using Time = std::array<int, 6>;

class Dttime : public differential::command::ScenarioTest {
protected:
    // DTTIME of each time in turn.
    static Scenario timing(const std::vector<Time>& times) {
        return {.swan =
                    [times](Outputs& out) {
                        for (const Time& inttim : times) {
                            out.add("DTTIME", dttime_(inttim.data()));
                        }
                    },
                .port =
                    [times](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (const Time& inttim : times) {
                            out.add("DTTIME", dttime(m, io, inttim));
                        }
                    }};
    }

    static std::string show(const Time& time) {
        return describe("(", time[0], ", ", time[1], ", ", time[2], ", ", time[3], ", ", time[4],
                        ", ", time[5], ")");
    }
};

TEST_F(Dttime, MatchesReference) {
    // The first and last day of each month, and the day before the last, of
    // leap and common years, from a reference day in another year.
    for (const int year :
         {1900, 1999, 2000, 2001, 2004, 2100, 0, 1, 3, 4, 100, 400, -1, -4, -100, -400, -401}) {
        std::vector<Time> times = {{1987, 5, 30, 15, 30, 0}};
        for (int month = 1; month <= 12; ++month) {
            times.push_back({year, month, 1, 0, 0, 0});
            times.push_back({year, month, 28, 23, 59, 59});
            times.push_back({year, month, 31, 12, 30, 45});
        }
        expect_same(timing(times), describe("DTTIME in each month of ", year));
    }

    const Time starts[] = {
        {2000, 1, 1, 0, 0, 0},    {2000, 2, 29, 23, 59, 59}, {0, 1, 1, 0, 0, 0},
        {1, 1, 1, 0, 0, 0},       {-1, 12, 31, 0, 0, 0},     {12345, 13, 1, 0, 0, 0},
        {2026, 0, 0, -1, -1, -1},
    };
    const std::vector<Time> later = {
        {2000, 1, 1, 0, 0, 0},
        {2000, 1, 1, 0, 0, 1},
        {2000, 1, 2, 0, 0, 0},
        {1999, 12, 31, 23, 59, 59},
        {2000, 3, 1, 0, 0, 0},
        {1900, 3, 1, 0, 0, 0},
        // Months and days out of their ranges.
        {2000, 0, 15, 0, 0, 0},
        {2000, -3, 15, 0, 0, 0},
        {2000, 13, 15, 0, 0, 0},
        {2000, 99, 15, 0, 0, 0},
        {2000, 100, 15, 0, 0, 0},
        {-999, 13, -999, 9999, 99999, -9999},
        {2000, 6, 0, 0, 0, 0},
        {2000, 6, -40, 0, 0, 0},
        {2000, 6, 400, 0, 0, 0},
        // Hours, minutes and seconds out of their ranges, and sums that
        // round in single precision.
        {2000, 1, 1, 25, 61, 3601},
        {2000, 1, 1, -1, -1, -1},
        {2000, 1, 1, 100000, 0, 1},
        {2000, 1, 1, 0, 1000000, 7},
        {2000, 1, 1, 0, 0, 123456789},
        {2017, 7, 13, 13, 13, 13},
        {2100, 12, 31, 23, 59, 59},
        {9999, 12, 31, 23, 59, 59},
        {99999, 12, 31, 23, 59, 59},
        {1, 1, 1, 0, 0, 1},
        {-4713, 1, 1, 12, 0, 0},
    };
    for (const Time& start : starts) {
        std::vector<Time> times = {start};
        times.insert(times.end(), later.begin(), later.end());
        expect_same(timing(times), describe("DTTIME from ", show(start)));
    }

    // A month above 12 at the first call.
    expect_same(timing({{2000, 14, 3, 1, 2, 3}, {2000, 14, 3, 1, 2, 4}}), "DTTIME from month 14");
}

}  // namespace
}  // namespace barracuda::swan
