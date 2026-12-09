// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIPOL against the reference: a field interpolated to output points over
// small regular grids, repeating and one-dimensional ones included, with
// points off every side of the grid, on and near grid lines, and land, dry
// and obstructed corners.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "output/swipol.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swipol_(const float* finp, const float* excval, const float* xc, const float* yc,
                        const int* mip, const int* cross, float* foutp, const int* kgrpnt,
                        const float* dep2);

namespace barracuda::swan {
namespace {

struct Grid {
    int mxc;
    int myc;
    int kreptx;
    bool oned;
};

TEST(Swipol, MatchesReference) {
    std::mt19937 rng(2944);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (const auto& grid : {Grid{5, 4, 0, false}, Grid{5, 4, 1, false}, Grid{2, 2, 0, false},
                             Grid{3, 2, 1, false}, Grid{6, 1, 0, true}, Grid{6, 1, 1, true}}) {
        model::Modules m{};
        m.swcomm3.mxc = grid.mxc;
        m.swcomm3.myc = grid.myc;
        m.swcomm3.mcgrd = grid.mxc * grid.myc + 1;
        m.swcomm3.depmin = 0.05F;
        m.swcomm3.oned = grid.oned;
        m.swcomm4.kreptx = grid.kreptx;
        differential::store(m);
        fortran::Io io;

        // A wave height field; about one point in six is land and one in
        // eight dry, a few at exactly the minimum depth.
        const auto mcgrd = static_cast<std::size_t>(m.swcomm3.mcgrd);
        std::vector<float> finp(mcgrd, 0.F);
        std::vector<float> dep2(mcgrd, 0.F);
        std::vector<int> kgrpnt(mcgrd - 1);
        for (std::size_t ip = 1; ip < mcgrd; ++ip) {
            finp[ip] = 0.2F + 3.F * unit(rng);
            const float u = unit(rng);
            dep2[ip] = u < 0.08F ? 0.02F : u < 0.12F ? m.swcomm3.depmin : 0.5F + 30.F * unit(rng);
            kgrpnt[ip - 1] = unit(rng) < 0.16F ? 1 : static_cast<int>(ip) + 1;
        }

        // Points over and around the grid, beyond it in x where it repeats,
        // and on and near the grid lines and SWIPOL's thresholds.
        const auto mxc = static_cast<float>(grid.mxc);
        const auto myc = static_cast<float>(grid.myc);
        std::uniform_real_distribution<float> xrange(-0.7F,
                                                     grid.kreptx == 0 ? mxc + 0.3F : 2.F * mxc);
        std::uniform_real_distribution<float> yrange(-0.7F, myc + 0.3F);
        std::vector<float> xc;
        std::vector<float> yc;
        for (int i = 0; i < 1500; ++i) {
            xc.push_back(xrange(rng));
            yc.push_back(yrange(rng));
        }
        const std::array offsets{-0.5F, -0.4999F, -0.0011F, -0.001F, -0.0009F,
                                 0.F,   0.0099F,  0.0101F,  0.5F};
        for (int ix = 0; ix <= grid.mxc; ++ix) {
            for (int iy = 0; iy <= grid.myc; ++iy) {
                for (const float dx : offsets) {
                    for (const float dy : offsets) {
                        xc.push_back(static_cast<float>(ix) + dx);
                        yc.push_back(static_cast<float>(iy) + dy);
                    }
                }
            }
        }
        const auto mip = static_cast<int>(xc.size());
        const std::size_t ncross = 4 * xc.size();
        const auto cross = std::make_unique<bool[]>(ncross);
        std::vector<int> cross_ref(ncross);
        for (std::size_t i = 0; i < ncross; ++i) {
            cross[i] = unit(rng) < 0.2F;
            cross_ref[i] = static_cast<int>(cross[i]);
        }

        const float excval = -9.F;
        std::vector<float> port(xc.size(), 1.F);
        std::vector<float> ref(xc.size(), 1.F);
        swipol(m, io, finp.data(), excval, xc.data(), yc.data(), mip, cross.get(), port.data(),
               kgrpnt.data(), dep2.data());
        swipol_(finp.data(), &excval, xc.data(), yc.data(), &mip, cross_ref.data(), ref.data(),
                kgrpnt.data(), dep2.data());
        EXPECT_EQ(differential::mismatches<float>(port, ref), "") << grid.mxc << " by " << grid.myc;
        const auto exceptions = std::count(ref.begin(), ref.end(), excval);
        EXPECT_GT(exceptions, mip / 20);
        EXPECT_GT(mip - exceptions, mip / 4);

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
