// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOBST against the reference, on regular grids with and without rotation,
// a curvilinear grid and a spherical grid, each with land, and on a grid of
// one row. The obstacles cross the grid at random, run along grid lines,
// have corners at grid points, overlap one another, lie outside the grid or
// have a single corner. NUMOBS is the length of the obstacle list, zero,
// smaller, or larger, when SWOBST stops at the end of the list. CROSS starts
// with values SWOBST should leave alone where no obstacle crosses a link.
// The test compares CROSS and the module state.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "grid/swobst.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swobst_(const float* xcgrid, const float* ycgrid, const int* kgrpnt, int* cross);

namespace barracuda::swan {
namespace {

struct Scenario {
    const char* name;
    int mxc = 16;
    int myc = 13;
    double x0 = 0.;
    double y0 = 0.;
    double dx = 100.;
    double dy = 80.;
    double alpha = 0.;
    bool curvilinear = false;
    // NUMOBS less the number of obstacles in the list.
    int numobs_offset = 0;
    bool no_obstacles = false;
    std::uint32_t seed = 1;
};

Scenario make(const char* name) {
    Scenario s{};
    s.name = name;
    return s;
}

model::Obstdat obstacle(const std::vector<std::array<double, 2>>& corners, const auto& x,
                        const auto& y) {
    model::Obstdat node{};
    node.ncrpts = static_cast<int>(corners.size());
    node.xcrp.allocate({node.ncrpts});
    node.ycrp.allocate({node.ncrpts});
    for (int k = 1; k <= node.ncrpts; ++k) {
        const auto& corner = corners.at(static_cast<std::size_t>(k - 1));
        node.xcrp(k) = x(corner[0], corner[1]);
        node.ycrp(k) = y(corner[0], corner[1]);
    }
    return node;
}

void check(const Scenario& s) {
    SCOPED_TRACE(s.name);
    const int mxc = s.mxc;
    const int myc = s.myc;
    std::mt19937 rng(s.seed);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run

    // Grid coordinates at fractional grid indices i, j from 0, so that
    // obstacle corners can be placed relative to the grid.
    const auto x = [&s](double i, double j) {
        double xi = s.x0 + std::cos(s.alpha) * i * s.dx - std::sin(s.alpha) * j * s.dy;
        if (s.curvilinear) {
            xi += 0.3 * s.dx * std::sin(0.4 * j) + 0.02 * s.dx * i * j;
        }
        return static_cast<float>(xi);
    };
    const auto y = [&s](double i, double j) {
        double yj = s.y0 + std::sin(s.alpha) * i * s.dx + std::cos(s.alpha) * j * s.dy;
        if (s.curvilinear) {
            yj += 0.25 * s.dy * std::cos(0.3 * i) + 0.01 * s.dy * i * i;
        }
        return static_cast<float>(yj);
    };
    std::vector<float> xcgrid(static_cast<std::size_t>(mxc) * myc);
    std::vector<float> ycgrid(xcgrid.size());
    std::vector<int> kgrpnt(xcgrid.size());
    int mcgrd = 1;
    std::bernoulli_distribution land_point(0.06);
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const std::size_t at =
                static_cast<std::size_t>(ix - 1) + (static_cast<std::size_t>(mxc) * (iy - 1));
            xcgrid[at] = x(ix - 1, iy - 1);
            ycgrid[at] = y(ix - 1, iy - 1);
            const bool land = (ix > mxc - 4 && iy > myc - 3 && myc > 1) || land_point(rng);
            kgrpnt[at] = land ? 1 : ++mcgrd;
        }
    }

    model::Modules m{};
    m.swcomm3.mxc = mxc;
    m.swcomm3.myc = myc;
    m.swcomm3.mcgrd = mcgrd;
    std::vector<model::Obstdat>& list = m.m_obsta.fobstac;
    list.clear();
    if (!s.no_obstacles) {
        const double ni = mxc - 1;
        const double nj = myc - 1;
        std::uniform_real_distribution<double> along_x(-1., ni + 1.);
        std::uniform_real_distribution<double> along_y(-1., nj + 1.);
        std::uniform_int_distribution<int> point_x(0, mxc - 1);
        std::uniform_int_distribution<int> point_y(0, myc - 1);
        // A breakwater of four corners at random.
        list.push_back(obstacle({{along_x(rng), along_y(rng)},
                                 {along_x(rng), along_y(rng)},
                                 {along_x(rng), along_y(rng)},
                                 {along_x(rng), along_y(rng)}},
                                x, y));
        // A dam along a grid line, from grid point to grid point.
        const double row = point_y(rng);
        list.push_back(obstacle({{1., row}, {ni - 2., row}}, x, y));
        // Sides between grid points, diagonal and along a grid column.
        const double col = point_x(rng);
        list.push_back(obstacle({{static_cast<double>(point_x(rng)), row},
                                 {col, static_cast<double>(point_y(rng))},
                                 {col, nj + 0.5},
                                 {-0.5, nj + 0.5}},
                                x, y));
        // A single corner, which has no sides.
        list.push_back(obstacle({{along_x(rng), along_y(rng)}}, x, y));
        // A long wall across the grid, crossing the breakwater and the dam,
        // through grid points at its middle corner.
        list.push_back(obstacle({{-2., -1.5}, {0.5 * ni, 0.5 * nj}, {ni + 2., nj + 1.5}}, x, y));
        // A breakwater outside the grid.
        list.push_back(obstacle({{ni + 3., -2.}, {ni + 5., nj + 2.}}, x, y));
        // A breakwater half way between grid lines.
        list.push_back(obstacle({{0.5, along_y(rng)}, {ni - 0.5, along_y(rng)}}, x, y));
    }
    if (list.empty()) {
        list.resize(1);
    }
    m.swcomm3.numobs = s.no_obstacles ? 0 : static_cast<int>(list.size()) + s.numobs_offset;

    std::vector<int> cross(2 * static_cast<std::size_t>(mcgrd));
    for (std::size_t k = 0; k < cross.size(); ++k) {
        cross[k] = k % 3 == 0 ? 0 : -static_cast<int>(k);
    }
    std::vector<int> cross_ref = cross;
    const std::vector<int> cross_before = cross;

    differential::store(m);
    fortran::Io io;
    swobst(m, io, xcgrid.data(), ycgrid.data(), kgrpnt.data(), cross.data());
    swobst_(xcgrid.data(), ycgrid.data(), kgrpnt.data(), cross_ref.data());
    EXPECT_EQ(differential::mismatches<int>(cross, cross_ref), "");
    if (!s.no_obstacles) {
        EXPECT_NE(cross, cross_before) << "no link crosses an obstacle";
    }

    model::Modules after{};
    differential::load(after);
    const auto state = differential::differences(m, after);
    EXPECT_TRUE(state.empty()) << "module state: " << (state.empty() ? "" : state.front());
}

TEST(Swobst, RegularGrid) {
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        Scenario s = make("regular");
        s.seed = seed;
        check(s);
    }
    Scenario s = make("regular, offset origin");
    s.x0 = 1250.;
    s.y0 = -730.;
    s.dx = 50.;
    s.dy = 75.;
    check(s);
}

TEST(Swobst, RotatedGrid) {
    for (const double alpha : {0.5, -1.2, 2.6}) {
        Scenario s = make("rotated");
        s.alpha = alpha;
        s.seed = 7;
        check(s);
    }
}

TEST(Swobst, CurvilinearGrid) {
    Scenario s = make("curvilinear");
    s.curvilinear = true;
    s.seed = 11;
    check(s);
}

TEST(Swobst, SphericalGrid) {
    Scenario s = make("spherical");
    s.x0 = 3.25;
    s.y0 = 51.5;
    s.dx = 0.01;
    s.dy = 0.0075;
    s.seed = 13;
    check(s);
}

TEST(Swobst, OneRow) {
    Scenario s = make("one row");
    s.myc = 1;
    s.mxc = 40;
    s.seed = 17;
    check(s);
}

TEST(Swobst, ObstacleCount) {
    Scenario s = make("fewer obstacles than listed");
    s.numobs_offset = -3;
    check(s);
    s = make("more obstacles than listed");
    s.numobs_offset = 4;
    check(s);
    s = make("no obstacles");
    s.no_obstacles = true;
    check(s);
}

}  // namespace
}  // namespace barracuda::swan
