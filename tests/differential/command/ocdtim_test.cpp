// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// OCDTIM against the reference: clock times at the turn of days, years and
// centuries, in a leap year, with a leap second, and with years of other
// widths, whose digits DATE_AND_TIME cuts to eight. SWAN's DATE_AND_TIME
// gives the time the test sets on the reference clock, and the port reads
// the same time from its clock.

#include <gtest/gtest.h>

#include <array>

#include "command/clock.hpp"
#include "command/ocdtim.hpp"
#include "reference_clock.hpp"
#include "scenario.hpp"

extern "C" void ocdtim_(int* prctim);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::FixedClock;
using differential::command::Outputs;
using differential::command::set_reference_time;

using Time = std::array<int, 6>;

class Ocdtim : public differential::command::ScenarioTest {
protected:
    static constexpr Time kUnset = {-11, -22, -33, -44, -55, -66};

    static void record(Outputs& out, const Time& prctim) {
        out.add("PRCTIM", describe(prctim[0], " ", prctim[1], " ", prctim[2], " ", prctim[3], " ",
                                   prctim[4], " ", prctim[5]));
    }
};

TEST_F(Ocdtim, MatchesReference) {
    // Year, month, day, hour, minute, second and millisecond.
    const LocalTime times[] = {
        {2026, 11, 29, 5, 40, 7, 123}, {1999, 12, 31, 23, 59, 59, 999},
        {2000, 1, 1, 0, 0, 0, 0},      {2000, 2, 29, 12, 0, 0, 500},
        {1970, 1, 1, 0, 0, 0, 0},      {2016, 12, 31, 23, 59, 60, 1},
        {800, 1, 2, 3, 4, 5, 6},       {12345, 6, 7, 8, 9, 10, 11},
    };
    for (const LocalTime& time : times) {
        expect_same({.swan =
                         [time](Outputs& out) {
                             set_reference_time(time);
                             Time prctim = kUnset;
                             ocdtim_(prctim.data());
                             record(out, prctim);
                         },
                     .port =
                         [time](model::Modules& m, fortran::Io& io, Outputs& out) {
                             const FixedClock clock(time);
                             Time prctim = kUnset;
                             ocdtim(m, io, clock, prctim);
                             record(out, prctim);
                         }},
                    describe("OCDTIM at ", time.year, "-", time.month, "-", time.day, " ",
                             time.hour, ":", time.minute, ":", time.second, ".", time.millisecond));
    }
}

}  // namespace
}  // namespace barracuda::swan
