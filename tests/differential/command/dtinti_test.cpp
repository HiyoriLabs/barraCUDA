// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTINTI against the reference: every day of the years 0 to 4, days around
// the turn of each 4-, 100- and 400-year cycle and a sweep across two of the
// 400-year cycles, at times of day around midnight where the 0.4-second
// tolerance decides the day; from the reference days 1, 0 and below, and
// 1 January 2000, with times before and after them.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "command/dtinti.hpp"
#include "scenario.hpp"

extern "C" void dtinti_(const double* timesc, int* inttim);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::Scenario;

using Time = std::array<int, 6>;

class Dtinti : public differential::command::ScenarioTest {
protected:
    // DTINTI of each time in turn, from the reference day refday.
    static Scenario splitting(int refday, const std::vector<double>& times) {
        return {.setup = [refday](model::Modules& m) { m.ocpcomm1.refday = refday; },
                .swan =
                    [times](Outputs& out) {
                        for (const double timesc : times) {
                            Time inttim = kUnset;
                            dtinti_(&timesc, inttim.data());
                            record(out, timesc, inttim);
                        }
                    },
                .port =
                    [times](model::Modules& m, fortran::Io&, Outputs& out) {
                        for (const double timesc : times) {
                            Time inttim = kUnset;
                            dtinti(m, timesc, inttim);
                            record(out, timesc, inttim);
                        }
                    }};
    }

    static constexpr double kDay = 86400.;

    // Times of day around midnight, either side of SWAN's tolerance of
    // 0.4 seconds, a default real.
    static std::vector<double> around_midnight() {
        const auto tolerance = static_cast<double>(0.4F);
        return {0.,
                0.39,
                -0.39,
                -tolerance,
                std::nextafter(-tolerance, -1.),
                -0.41,
                kDay - 0.41,
                kDay - tolerance,
                std::nextafter(kDay - tolerance, 0.),
                kDay - 0.39,
                43200.5};
    }

private:
    static constexpr Time kUnset = {-11, -22, -33, -44, -55, -66};

    static void record(Outputs& out, double timesc, const Time& inttim) {
        out.add("TIMESC", timesc);
        out.add("INTTIM", describe(inttim[0], " ", inttim[1], " ", inttim[2], " ", inttim[3], " ",
                                   inttim[4], " ", inttim[5]));
    }
};

TEST_F(Dtinti, MatchesReference) {
    // Every day of the years 0 to 4, at noon.
    std::vector<double> days;
    for (int day = 0; day <= 4 * 366; ++day) {
        days.push_back(day * kDay + 43200.25);
    }
    expect_same(splitting(1, days), "DTINTI on each day of the years 0 to 4");

    // Days around the turn of each cycle, at times around midnight.
    const int cycle = 146097;
    const int century = 36524;
    const int four_years = 1461;
    std::vector<double> turns;
    for (const int turn :
         {365, 366, 731, four_years, 2 * four_years, century, century + 1, century + four_years,
          2 * century, 3 * century, 4 * century, cycle, cycle + century, cycle + 3 * century,
          cycle + 3 * century + 24 * four_years, 5 * cycle, 5 * cycle + 366, 7 * cycle - 1}) {
        for (int day = turn - 3; day <= turn + 3; ++day) {
            for (const double time : around_midnight()) {
                turns.push_back(day * kDay + time);
            }
        }
    }
    expect_same(splitting(1, turns), "DTINTI around the turn of each cycle");

    // A sweep across two 400-year cycles.
    std::vector<double> sweep;
    for (int day = 0; day <= 2 * cycle; day += 89) {
        sweep.push_back(day * kDay + 12345.678);
    }
    expect_same(splitting(1, sweep), "DTINTI across two 400-year cycles");

    // Times before and after reference days of SWAN runs and below the
    // first day.
    std::vector<double> times = around_midnight();
    for (const double time : {-1e9, -3.15e9, -kDay - 0.5, -kDay, -kDay + 0.5, -3600.25, 59.999,
                              3599.999, 1e9, 3.15e9, 2.5e10, 1234567.890123}) {
        times.push_back(time);
    }
    // 1 January 2000, 1 March 2000 and 31 December 1899 by DTTIME's count.
    for (const int refday : {730486, 730546, 693961, 1, 0, -1, -800}) {
        expect_same(splitting(refday, times), describe("DTINTI from the reference day ", refday));
    }
}

}  // namespace
}  // namespace barracuda::swan
