// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EQDBLE against the reference, on equal, nearly equal and distinct pairs,
// pairs equal in single precision only, signed zeros, subnormals,
// infinities and NaN, with and without the trace.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "command/eqdble.hpp"
#include "scenario.hpp"

extern "C" int eqdble_(const double* dble1, const double* dble2);

namespace barracuda::swan {
namespace {

using differential::command::describe;
using differential::command::Outputs;

class Eqdble : public differential::command::ScenarioTest {};

TEST_F(Eqdble, MatchesReference) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double tiny = std::numeric_limits<double>::min();
    constexpr double sub = std::numeric_limits<double>::denorm_min();
    const std::vector<std::pair<double, double>> pairs = {
        {0., 0.},
        {0., -0.},
        {1., 1.},
        {-9., -9.},
        {1., std::nextafter(1., 2.)},
        {1., 1. + 1e-12},
        {0.1, static_cast<double>(0.1F)},
        {1e-300, 1e-300},
        {tiny, 0.},
        {tiny, -tiny},
        {sub, 0.},
        {sub, -sub},
        {tiny + sub, tiny},
        {inf, inf},
        {inf, -inf},
        {inf, 1.},
        {nan, nan},
        {nan, 1.},
        {1., nan},
        {-nan, -nan},
        {1.7e308, -1.7e308},
        {1.234567890123e9, 1.234567890123e9},
    };
    for (const int itrace : {0, 3}) {
        expect_same({.setup = [itrace](model::Modules& m) { m.ocpcomm4.itrace = itrace; },
                     .swan =
                         [&pairs](Outputs& out) {
                             for (const auto& [a, b] : pairs) {
                                 out.add("EQDBLE", eqdble_(&a, &b) != 0);
                             }
                         },
                     .port =
                         [&pairs](model::Modules& m, fortran::Io& io, Outputs& out) {
                             for (const auto& [a, b] : pairs) {
                                 out.add("EQDBLE", eqdble(m, io, a, b));
                             }
                         }},
                    describe("EQDBLE with ITRACE ", itrace));
    }
}

}  // namespace
}  // namespace barracuda::swan
