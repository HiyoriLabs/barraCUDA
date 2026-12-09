// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RANGE4 against the reference: the direction range over which the
// quadruplet work arrays are filled. The cases cover every IQUAD branch
// (1 and 2 take the sweep's directions, the others the full circle), each
// direction offset the larger, and sweeps reaching exactly the bounds FAC4WW
// sets, where one more direction would overrun them. Now and then the
// frequency bounds leave the maxima, which RANGE4 reports; and the test
// output of ITEST 60, with and without TESTFL.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/range4.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void range4_(int* wwint, const int* iddlow, const int* iddtop);

namespace barracuda::swan {
namespace {

TEST(Range4, MatchesReference) {
    model::Modules m{};
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(46, "range4_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 46;
    m.ocpcomm4.prtest = 46;
    int printed = 0;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::vector<int> port;
    std::vector<int> reference;
    const std::array<int, 9> iquads{-1, 0, 1, 2, 3, 4, 5, 8, 51};
    for (int sample = 0; sample < 2000; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        c.iquad = iquads.at(static_cast<std::size_t>(sample) % iquads.size());
        c.mdc = std::uniform_int_distribution<int>(1, 72)(rng);
        c.msc = std::uniform_int_distribution<int>(4, 60)(rng);
        m.swcomm4.testfl = sample % 2 == 1;
        m.ocpcomm4.itest = sample % 8 < 2 ? 60 : 0;
        differential::store(m);

        // WWINT as FAC4WW leaves it, but for the direction offsets, which
        // are drawn so that either can be the larger.
        std::array<int, 24> wwint{};
        for (int& value : wwint) {
            value = std::uniform_int_distribution<int>(-50, 50)(rng);
        }
        const int idp1 = std::uniform_int_distribution<int>(1, 12)(rng);
        const int idm1 = sample % 7 == 3 ? idp1 : std::uniform_int_distribution<int>(1, 12)(rng);
        const int offset = std::max(idm1, idp1);
        wwint[1] = idp1;
        wwint[3] = idm1;
        const int ism1 = std::uniform_int_distribution<int>(-6, 0)(rng);
        const int isp1 = std::uniform_int_distribution<int>(1, 4)(rng);
        wwint[8] = 1 + ism1;
        wwint[9] = c.msc + isp1 - ism1;
        wwint[14] = wwint[8];
        wwint[15] = wwint[9];
        wwint[16] = 1 - c.mdc - offset;
        wwint[17] = c.mdc + c.mdc + offset;
        if (sample % 25 == 3) {
            wwint[sample % 2 == 0 ? 14 : 15] += sample % 2 == 0 ? 1 : -1;
        }

        // Sweeps within the bounds, now and then reaching them exactly.
        int iddlow = std::uniform_int_distribution<int>(1 - c.mdc, c.mdc)(rng);
        int iddtop = std::uniform_int_distribution<int>(iddlow, 2 * c.mdc)(rng);
        if (sample % 5 == 1) {
            iddlow = 1 - c.mdc;
        }
        if (sample % 5 == 2) {
            iddtop = 2 * c.mdc;
        }
        std::array<int, 24> port_wwint = wwint;
        std::array<int, 24> reference_wwint = wwint;
        range4(m, io, port_wwint.data(), iddlow, iddtop);
        range4_(reference_wwint.data(), &iddlow, &iddtop);
        port.insert(port.end(), port_wwint.begin(), port_wwint.end());
        reference.insert(reference.end(), reference_wwint.begin(), reference_wwint.end());
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << sample;
        printed += port_text.empty() ? 0 : 1;
    }
    EXPECT_EQ(differential::mismatches<int>(port, reference), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
    EXPECT_GT(printed, 0);
}

}  // namespace
}  // namespace barracuda::swan
