// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EVALF against the reference: points across a curvilinear grid, on its
// nodes and on its last row and column, where the cell index steps back.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "output/evalf.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void evalf_(const float* xc, const float* yc, float* xvc, float* yvc,
                       const float* xcgrid, const float* ycgrid);

namespace barracuda::swan {
namespace {

TEST(Evalf, MatchesReference) {
    std::mt19937 rng(2225);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (const auto& [mxc, myc] : {std::pair{5, 4}, std::pair{2, 2}, std::pair{7, 3}}) {
        model::Modules m{};
        m.swcomm3.mxc = mxc;
        m.swcomm3.myc = myc;
        differential::store(m);
        fortran::Io io;

        // A rotated, stretched and slightly distorted grid in metres.
        const auto size = static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc);
        std::vector<float> xcgrid(size);
        std::vector<float> ycgrid(size);
        for (int iy = 0; iy < myc; ++iy) {
            for (int ix = 0; ix < mxc; ++ix) {
                const auto k = static_cast<std::size_t>(ix) +
                               static_cast<std::size_t>(mxc) * static_cast<std::size_t>(iy);
                const auto x = static_cast<float>(ix);
                const auto y = static_cast<float>(iy);
                xcgrid[k] = ((1250.F + 410.F * x) - 95.F * y) + 30.F * unit(rng);
                ycgrid[k] = ((-3200.F + 120.F * x) + 385.F * y) + 30.F * unit(rng);
            }
        }

        std::vector<std::pair<float, float>> points;
        for (int iy = 1; iy <= myc; ++iy) {
            for (int ix = 1; ix <= mxc; ++ix) {
                points.emplace_back(static_cast<float>(ix), static_cast<float>(iy));
            }
        }
        std::uniform_real_distribution<float> xc(1.F, static_cast<float>(mxc));
        std::uniform_real_distribution<float> yc(1.F, static_cast<float>(myc));
        for (int i = 0; i < 2000; ++i) {
            points.emplace_back(xc(rng), yc(rng));
        }

        std::vector<float> port;
        std::vector<float> ref;
        for (const auto& [x, y] : points) {
            float xvc = 0.F;
            float yvc = 0.F;
            evalf(m, io, x, y, xvc, yvc, xcgrid.data(), ycgrid.data());
            port.push_back(xvc);
            port.push_back(yvc);
            evalf_(&x, &y, &xvc, &yvc, xcgrid.data(), ycgrid.data());
            ref.push_back(xvc);
            ref.push_back(yvc);
        }
        EXPECT_EQ(differential::mismatches<float>(port, ref), "") << mxc << " by " << myc;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
