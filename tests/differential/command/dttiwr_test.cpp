// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTTIWR against the reference: each coding and wrong ones, for times before
// and after the reference day, with fractions of a second, and times so large
// that the year overflows its field.

#include <gtest/gtest.h>

#include <cstddef>
#include <string_view>
#include <vector>

#include "command/dttiwr.hpp"
#include "fortran/character.hpp"
#include "scenario.hpp"

extern "C" void dttiwr_(char* result, std::size_t result_len, const int* iopt,
                        const double* timesc);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;
using differential::command::Scenario;

class Dttiwr : public differential::command::ScenarioTest {
protected:
    // DTTIWR (iopt, each time) in turn, from the reference day refday.
    static Scenario writing(int refday, int iopt, const std::vector<double>& times) {
        return {.setup = [refday](model::Modules& m) { m.ocpcomm1.refday = refday; },
                .swan =
                    [iopt, times](Outputs& out) {
                        for (const double timesc : times) {
                            fortran::Character<18> result = kOld;
                            dttiwr_(result.data(), fortran::Character<18>::len(), &iopt, &timesc);
                            record(out, timesc, result);
                        }
                    },
                .port =
                    [iopt, times](model::Modules& m, fortran::Io& io, Outputs& out) {
                        for (const double timesc : times) {
                            record(out, timesc, dttiwr(m, io, iopt, timesc));
                        }
                    }};
    }

private:
    static constexpr std::string_view kOld = "abcdefghijklmnopqr";

    static void record(Outputs& out, double timesc, const fortran::Character<18>& result) {
        out.add("TIMESC", timesc);
        out.add("DTTIWR", result);
    }
};

TEST_F(Dttiwr, MatchesReference) {
    constexpr double kDay = 86400.;
    // Around the reference day, fractions of a second either side of DTINTI's
    // 0.4-second tolerance, a leap day, and years too wide for I4 and I2.
    const std::vector<double> times = {0.,
                                       0.39,
                                       0.41,
                                       -0.39,
                                       -0.41,
                                       59.999,
                                       3599.6,
                                       43200.5,
                                       kDay - 0.2,
                                       -kDay,
                                       -3600.25,
                                       1234567.890123,
                                       59. * kDay + 1.,
                                       1e9,
                                       -1e9,
                                       -3.15e9,
                                       3.15e9,
                                       2.5e10,
                                       1e11,
                                       4e11};
    // 1 January 2000, 1 March 2000 and 31 December 1899 by DTTIME's count,
    // and day 1.
    for (const int refday : {730486, 730546, 693961, 1}) {
        for (const int iopt : {1, 2, 3, 4, 5, 6}) {
            expect_same(writing(refday, iopt, times),
                        describe("DTTIWR in coding ", iopt, " from the reference day ", refday));
        }
    }
    // A wrong coding leaves the string blank and reports an error.
    for (const int iopt : {0, 7, -1}) {
        expect_same(writing(730486, iopt, {0., 1e9}), describe("DTTIWR in coding ", iopt));
    }
}

}  // namespace
}  // namespace barracuda::swan
