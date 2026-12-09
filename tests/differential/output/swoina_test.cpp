// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOINA against the reference: output points across small regular grids,
// on and near grid lines, with land and dry corners and obstacles, on
// grids that repeat in x and on one-dimensional grids.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "output/swoina.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swoina_(const float* xc, const float* yc, const float* ac2, float* acloc,
                        const int* kgrpnt, const float* depxy, const int* cross, int* excpt);

namespace barracuda::swan {
namespace {

struct Grid {
    int mxc;
    int myc;
    int kreptx;
    bool oned;
};

TEST(Swoina, MatchesReference) {
    std::mt19937 rng(4943);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (const auto& grid : {Grid{5, 4, 0, false}, Grid{5, 4, 1, false}, Grid{2, 2, 0, false},
                             Grid{2, 3, 1, false}, Grid{6, 1, 0, true}, Grid{6, 1, 1, true}}) {
        model::Modules m{};
        const auto g = testing::spectral_grid(m, 12, 10, 0.05F, 1.F, 0.F);
        m.swcomm3.mxc = grid.mxc;
        m.swcomm3.myc = grid.myc;
        m.swcomm3.mcgrd = grid.mxc * grid.myc + 1;
        m.swcomm3.depmin = 0.05F;
        m.swcomm3.oned = grid.oned;
        m.swcomm4.kreptx = grid.kreptx;
        differential::store(m);
        fortran::Io io;

        // Point 1 is SWAN's dummy point; about one point in six is land and
        // one in eight dry, a few at exactly the minimum depth.
        const auto mcgrd = static_cast<std::size_t>(m.swcomm3.mcgrd);
        const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
        std::vector<float> ac2(nspec * mcgrd, 0.F);
        std::vector<float> depxy(mcgrd, 0.F);
        std::vector<int> kgrpnt(mcgrd - 1);
        for (std::size_t ip = 1; ip < mcgrd; ++ip) {
            const auto spectrum = testing::jonswap(g, 0.5F + 3.F * unit(rng), 5.F + 7.F * unit(rng),
                                                   6.3F * unit(rng), rng);
            std::copy(spectrum.begin(), spectrum.end(),
                      ac2.begin() + static_cast<std::ptrdiff_t>(ip * nspec));
            const float u = unit(rng);
            depxy[ip] = u < 0.08F ? 0.02F : u < 0.12F ? m.swcomm3.depmin : 0.5F + 30.F * unit(rng);
            kgrpnt[ip - 1] = unit(rng) < 0.16F ? 1 : static_cast<int>(ip) + 1;
        }

        // Points spread over the grid, beyond it in x where the grid repeats,
        // on the grid lines and within the 0.01 snapping distance of them.
        const float xlow = grid.kreptx == 0 ? -0.99F : -2.9F;
        const float xhigh = static_cast<float>(grid.mxc) - (grid.kreptx == 0 ? 0.01F : -1.9F);
        std::uniform_real_distribution<float> xc(xlow, xhigh);
        std::uniform_real_distribution<float> yc(-0.99F, static_cast<float>(grid.myc) - 0.01F);
        std::vector<std::pair<float, float>> points;
        points.reserve(1500);
        for (int i = 0; i < 1500; ++i) {
            points.emplace_back(xc(rng), yc(rng));
        }
        const std::array offsets{-0.0099F, -0.005F, 0.F, 0.005F, 0.0099F, 0.0101F, 0.5F};
        for (int ix = 0; ix < grid.mxc; ++ix) {
            for (int iy = 0; iy < grid.myc; ++iy) {
                for (const float dx : offsets) {
                    for (const float dy : offsets) {
                        const float x = static_cast<float>(ix) + dx;
                        const float y = static_cast<float>(iy) + dy;
                        if (x > -1.F && y > -1.F && y < static_cast<float>(grid.myc) &&
                            (grid.kreptx != 0 || x < static_cast<float>(grid.mxc))) {
                            points.emplace_back(x, y);
                        }
                    }
                }
            }
        }

        std::vector<float> port;
        std::vector<float> ref;
        std::vector<int> port_excpt;
        std::vector<int> ref_excpt;
        std::vector<float> acloc(nspec);
        for (const auto& [x, y] : points) {
            std::array<bool, 4> cross{};
            std::array<int, 4> cross_ref{};
            for (std::size_t jc = 0; jc < 4; ++jc) {
                cross[jc] = unit(rng) < 0.2F;
                cross_ref[jc] = static_cast<int>(cross[jc]);
            }
            std::fill(acloc.begin(), acloc.end(), -1.F);
            bool excpt = false;
            swoina(m, io, x, y, ac2.data(), acloc.data(), kgrpnt.data(), depxy.data(), cross.data(),
                   excpt);
            port.insert(port.end(), acloc.begin(), acloc.end());
            port_excpt.push_back(static_cast<int>(excpt));
            std::fill(acloc.begin(), acloc.end(), -1.F);
            int excpt_ref = 0;
            swoina_(&x, &y, ac2.data(), acloc.data(), kgrpnt.data(), depxy.data(), cross_ref.data(),
                    &excpt_ref);
            ref.insert(ref.end(), acloc.begin(), acloc.end());
            ref_excpt.push_back(excpt_ref);
        }
        EXPECT_EQ(differential::mismatches<float>(port, ref), "") << grid.mxc << " by " << grid.myc;
        EXPECT_EQ(differential::mismatches<int>(port_excpt, ref_excpt), "");
        const auto exceptions = std::count(ref_excpt.begin(), ref_excpt.end(), 1);
        EXPECT_GT(exceptions, 0);
        EXPECT_LT(exceptions, static_cast<std::ptrdiff_t>(ref_excpt.size()) / 2);

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
