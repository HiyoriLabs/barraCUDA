// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SEPARAREA against the reference: the centre of a 3 by 3 grid under all 256
// wet and dry patterns of its neighbours, and every point of and around
// random masks, with IDIR starting from each of its values and from junk
// that SEPARAREA leaves alone when no case applies.

#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/random_grids.hpp"
#include "grid/separarea.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void separarea_(const int* ix, const int* iy, const int* kgrpnt, int* idir);

namespace barracuda::swan {
namespace {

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
            for (const int start : {-5, 1, 2, 3, 4}) {
                int idir_port = start;
                int idir_ref = start;
                separarea(m, io, ix, iy, kgrpnt.data(), idir_port);
                separarea_(&ix, &iy, kgrpnt.data(), &idir_ref);
                port.push_back(idir_port);
                ref.push_back(idir_ref);
            }
        }
    }
    EXPECT_EQ(differential::mismatches<int>(port, ref), "") << "mxc " << mxc << " myc " << myc;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
}

TEST(Separarea, AllNeighbourPatterns) {
    for (unsigned pattern = 0; pattern < 256; ++pattern) {
        compare_all_points(3, 3, differential::neighbour_kgrpnt(pattern), 2);
    }
}

TEST(Separarea, RandomMasks) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int mxc = 1; mxc <= 5; ++mxc) {
        for (int myc = 1; myc <= 5; ++myc) {
            for (const double wet : {0.5, 0.8, 1.0}) {
                compare_all_points(mxc, myc, differential::random_kgrpnt(rng, mxc, myc, wet), -1);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
