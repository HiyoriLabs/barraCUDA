// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// AC2TST against the reference. AC2TST only prints, when ITEST is 100 or
// more and the test flag is set; until the I/O runtime lands the test
// covers the other combinations, in which neither side does anything.

#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "output/ac2tst.hpp"
#include "support/modules_bridge.hpp"

extern "C" void ac2tst_(const int* xytst, const float* ac2, const int* kgrpnt);

namespace barracuda::swan {
namespace {

TEST(Ac2tst, PrintsNothingBelowItest100OrWithoutTheTestFlag) {
    for (const auto& [itest, testfl] :
         {std::pair{0, false}, std::pair{0, true}, std::pair{99, true}, std::pair{150, false}}) {
        model::Modules m{};
        m.ocpcomm4.itest = itest;
        m.swcomm4.testfl = testfl;
        m.swcomm4.nptst = 2;
        m.swcomm3.mdc = 3;
        m.swcomm3.msc = 2;
        m.swcomm3.mxc = 2;
        m.swcomm3.myc = 2;
        m.swcomm3.mcgrd = 5;
        differential::store(m);
        fortran::Io io;

        const std::vector<int> xytst{1, 2, 2, 1};
        const std::vector<float> ac2(30, 0.25F);
        const std::vector<int> kgrpnt{2, 3, 4, 5};
        ac2tst(m, io, xytst.data(), ac2.data(), kgrpnt.data());
        ac2tst_(xytst.data(), ac2.data(), kgrpnt.data());

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << itest << " " << testfl;
    }
}

}  // namespace
}  // namespace barracuda::swan
