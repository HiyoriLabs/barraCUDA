// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// VALIDBP against the reference: the centre of a 3 by 3 grid under all 256
// wet and dry patterns of its neighbours, and every point of and around
// random masks on grids of 1 to 6 by 1 to 6 points.

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/random_grids.hpp"
#include "grid/validbp.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" int validbp_(const int* ix, const int* iy, const int* kgrpnt, int* wnp);

namespace barracuda::swan {
namespace {

// VALIDBP and WNP of the port and the reference at every point from (-1, -1)
// to (mxc + 2, myc + 2), WNP starting from junk.
void compare_all_points(int mxc, int myc, const std::vector<int>& kgrpnt, int first_point) {
    model::Modules m{};
    m.swcomm3.mxc = mxc;
    m.swcomm3.myc = myc;
    differential::store(m);
    fortran::Io io;

    std::vector<int> port;
    std::vector<int> ref;
    for (int iy = first_point; iy <= myc + 1 - first_point; ++iy) {
        for (int ix = first_point; ix <= mxc + 1 - first_point; ++ix) {
            int wnp_port = -77;
            int wnp_ref = -77;
            port.push_back(validbp(m, io, ix, iy, kgrpnt.data(), wnp_port) ? 1 : 0);
            port.push_back(wnp_port);
            ref.push_back(validbp_(&ix, &iy, kgrpnt.data(), &wnp_ref) != 0 ? 1 : 0);
            ref.push_back(wnp_ref);
        }
    }
    EXPECT_EQ(differential::mismatches<int>(port, ref), "") << "mxc " << mxc << " myc " << myc;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
}

TEST(Validbp, AllNeighbourPatterns) {
    for (unsigned pattern = 0; pattern < 256; ++pattern) {
        compare_all_points(3, 3, differential::neighbour_kgrpnt(pattern), 2);
    }
}

TEST(Validbp, RandomMasks) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int mxc = 1; mxc <= 6; ++mxc) {
        for (int myc = 1; myc <= 6; ++myc) {
            for (const double wet : {0.4, 0.7, 0.9, 1.0}) {
                compare_all_points(mxc, myc, differential::random_kgrpnt(rng, mxc, myc, wet), -1);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
