// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PVALID against the reference, at every point of and around random masks on
// grids of 1 to 5 by 1 to 5 points.

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/pvalid.hpp"
#include "grid/random_grids.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" int pvalid_(const int* ix, const int* iy, const int* kgrpnt);

namespace barracuda::swan {
namespace {

TEST(Pvalid, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int mxc = 1; mxc <= 5; ++mxc) {
        for (int myc = 1; myc <= 5; ++myc) {
            for (const double wet : {0.3, 0.7, 1.0}) {
                const std::vector<int> kgrpnt = differential::random_kgrpnt(rng, mxc, myc, wet);
                model::Modules m{};
                m.swcomm3.mxc = mxc;
                m.swcomm3.myc = myc;
                differential::store(m);
                fortran::Io io;

                std::vector<int> port;
                std::vector<int> ref;
                for (int iy = -1; iy <= myc + 2; ++iy) {
                    for (int ix = -1; ix <= mxc + 2; ++ix) {
                        port.push_back(pvalid(m, io, ix, iy, kgrpnt.data()) ? 1 : 0);
                        ref.push_back(pvalid_(&ix, &iy, kgrpnt.data()) != 0 ? 1 : 0);
                    }
                }
                EXPECT_EQ(differential::mismatches<int>(port, ref), "")
                    << "mxc " << mxc << " myc " << myc << " wet " << wet;

                model::Modules after{};
                differential::load(after);
                const std::vector<std::string> differences = differential::differences(m, after);
                EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
