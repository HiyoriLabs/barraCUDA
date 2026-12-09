// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTTIST against the reference: each coding for times in leap and common
// years, either side of 2000, with years of each width, values too wide or
// negative for their fields, and a string that held other text. The codings
// with a two-digit year also change DTTIME, which the tests record.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include "command/dttist.hpp"
#include "fortran/character.hpp"
#include "scenario.hpp"

extern "C" void dttist_(const int* iopt, char* timstr, int* dttime, std::size_t timstr_len);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::Scenario;

using Time = std::array<int, 6>;

class Dttist : public differential::command::ScenarioTest {
protected:
    // DTTIST (iopt, TIMSTR, each time) in turn, with TIMSTR holding other
    // text at each call.
    static Scenario writing(int iopt, const std::vector<Time>& times) {
        return {.swan =
                    [iopt, times](Outputs& out) {
                        for (Time dttime : times) {
                            fortran::Character<24> timstr = kOld;
                            dttist_(&iopt, timstr.data(), dttime.data(), timstr.len());
                            record(out, timstr, dttime);
                        }
                    },
                .port =
                    [iopt, times](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (Time dttime : times) {
                            fortran::Character<24> timstr = kOld;
                            dttist(m, io, iopt, timstr, dttime);
                            record(out, timstr, dttime);
                        }
                    }};
    }

private:
    static constexpr std::string_view kOld = "abcdefghijklmnopqrstuvwx";

    static void record(Outputs& out, const fortran::Character<24>& timstr, const Time& dttime) {
        out.add("TIMSTR", timstr);
        out.add("DTTIME", describe(dttime[0], " ", dttime[1], " ", dttime[2], " ", dttime[3], " ",
                                   dttime[4], " ", dttime[5]));
    }
};

TEST_F(Dttist, MatchesReference) {
    // Months stay within 1 to 12: coding 2 names the month by MONC(month),
    // which SWAN does not check.
    std::vector<Time> times = {
        {1987, 5, 30, 15, 30, 0},   {2000, 2, 29, 23, 59, 59},  {1999, 12, 31, 0, 0, 0},
        {2029, 1, 1, 1, 1, 1},      {1930, 6, 15, 9, 5, 7},     {1900, 3, 1, 12, 0, 0},
        {2000, 1, 1, 0, 0, 0},      {2099, 11, 9, 10, 20, 30},  {12345, 4, 5, 6, 7, 8},
        {999, 7, 4, 4, 4, 4},       {5, 8, 0, 0, 0, 0},         {-12, 9, 99, 100, -1, -10},
        {2150, 10, 10, 10, 10, 10}, {1850, 10, 10, 10, 10, 10}, {1999, 1, 2, 3, 4, 5},
    };
    for (int month = 1; month <= 12; ++month) {
        times.push_back({2026, month, month, month, month, month});
    }
    for (const int iopt : {1, 2, 3, 4, 5, 6}) {
        expect_same(writing(iopt, times), describe("DTTIST in coding ", iopt));
    }
}

}  // namespace
}  // namespace barracuda::swan
