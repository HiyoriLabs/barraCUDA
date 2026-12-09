// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NEWT1D against the reference, on 1-D grids that run straight, bend and
// double back, with dry points that break them into pieces and wet points
// that coincide. Points lie on the grid points, on and beside the steps,
// before the first point and beyond the last, and where the grid doubles
// back, so that their projection falls on more than one step. The test
// compares XC, YC, FIND and the module state.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/newt1d.hpp"
#include "grid/random_grids.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void newt1d_(const float* xp, const float* yp, const float* xcgrid, const float* ycgrid,
                        const int* kgrpnt, float* xc, float* yc, int* find);

namespace barracuda::swan {
namespace {

struct Grid {
    int mxc = 0;
    int myc = 1;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    std::vector<int> kgrpnt;

    [[nodiscard]] float x(int ix) const { return xcgrid[static_cast<std::size_t>(ix - 1)]; }
    [[nodiscard]] float y(int ix) const { return ycgrid[static_cast<std::size_t>(ix - 1)]; }
};

// Compares NEWT1D at (xp, yp); returns whether the reference found it.
bool compare(const Grid& g, float xp, float yp, const std::string& what) {
    model::Modules m{};
    m.swcomm3.mxc = g.mxc;
    m.swcomm3.myc = g.myc;
    m.swcomm3.oned = true;
    differential::store(m);
    fortran::Io io;

    // NEWT1D leaves XC and YC alone if it finds nothing.
    float xc_port = -7.25F;
    float yc_port = 3.5F;
    float xc_ref = xc_port;
    float yc_ref = yc_port;
    bool find_port = true;
    int find_ref = 1;
    newt1d(m, io, xp, yp, g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(), xc_port, yc_port,
           find_port);
    newt1d_(&xp, &yp, g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(), &xc_ref, &yc_ref,
            &find_ref);
    std::ostringstream where;
    where << what << ", point " << xp << " " << yp << ", mxc " << g.mxc << " myc " << g.myc;
    EXPECT_EQ(differential::bits(xc_port), differential::bits(xc_ref)) << where.str();
    EXPECT_EQ(differential::bits(yc_port), differential::bits(yc_ref)) << where.str();
    EXPECT_EQ(static_cast<int>(find_port), find_ref) << where.str();

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
    return find_ref != 0;
}

// A grid of mxc points from (x0, y0) whose steps turn by up to turn degrees
// each and are between lo and hi long. A second row, if any, is a shifted
// copy with its own mask, which NEWT1D must ignore.
Grid polyline(std::mt19937& rng, int mxc, int myc, double turn, double lo, double hi, double wet) {
    std::uniform_real_distribution<double> origin(-500., 500.);
    std::uniform_real_distribution<double> heading(0., 2. * std::numbers::pi);
    std::uniform_real_distribution<double> bend(-turn * std::numbers::pi / 180.,
                                                turn * std::numbers::pi / 180.);
    std::uniform_real_distribution<double> length(lo, hi);
    Grid g;
    g.mxc = mxc;
    g.myc = myc;
    g.kgrpnt = differential::random_kgrpnt(rng, mxc, myc, wet);
    double x = origin(rng);
    double y = origin(rng);
    double angle = heading(rng);
    for (int ix = 1; ix <= mxc; ++ix) {
        g.xcgrid.push_back(static_cast<float>(x));
        g.ycgrid.push_back(static_cast<float>(y));
        const double step = length(rng);
        x += step * std::cos(angle);
        y += step * std::sin(angle);
        angle += bend(rng);
    }
    for (int iy = 2; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            g.xcgrid.push_back(g.x(ix) + (37.F * static_cast<float>(iy)));
            g.ycgrid.push_back(g.y(ix) - (11.F * static_cast<float>(iy)));
        }
    }
    return g;
}

// Compares the grid points, points on and beside each step, points beyond
// either end and points scattered around the grid. Returns the number found.
int compare_points(std::mt19937& rng, const Grid& g, const std::string& what) {
    std::uniform_real_distribution<float> fraction(-0.1F, 1.1F);
    std::uniform_real_distribution<float> side(-0.5F, 0.5F);
    int found = 0;
    for (int ix = 1; ix <= g.mxc; ++ix) {
        found += static_cast<int>(compare(g, g.x(ix), g.y(ix), what + ", grid point"));
    }
    for (int ix = 2; ix <= g.mxc; ++ix) {
        const float dx = g.x(ix) - g.x(ix - 1);
        const float dy = g.y(ix) - g.y(ix - 1);
        for (int k = 0; k < 3; ++k) {
            const float r = fraction(rng);
            const float s = side(rng);
            const float xp = g.x(ix - 1) + (r * dx) - (s * dy);
            const float yp = g.y(ix - 1) + (r * dy) + (s * dx);
            found += static_cast<int>(compare(g, xp, yp, what + ", step"));
        }
    }
    if (g.mxc >= 2) {
        const float dx = g.x(g.mxc) - g.x(g.mxc - 1);
        const float dy = g.y(g.mxc) - g.y(g.mxc - 1);
        found += static_cast<int>(
            compare(g, g.x(g.mxc) + (0.3F * dx), g.y(g.mxc) + (0.3F * dy), what + ", beyond"));
        const float ex = g.x(2) - g.x(1);
        const float ey = g.y(2) - g.y(1);
        found += static_cast<int>(
            compare(g, g.x(1) - (0.3F * ex), g.y(1) - (0.3F * ey), what + ", before"));
    }
    float xmin = g.x(1);
    float xmax = g.x(1);
    float ymin = g.y(1);
    float ymax = g.y(1);
    for (int ix = 2; ix <= g.mxc; ++ix) {
        xmin = std::fmin(xmin, g.x(ix));
        xmax = std::fmax(xmax, g.x(ix));
        ymin = std::fmin(ymin, g.y(ix));
        ymax = std::fmax(ymax, g.y(ix));
    }
    std::uniform_real_distribution<float> px(xmin - 50.F, xmax + 50.F);
    std::uniform_real_distribution<float> py(ymin - 50.F, ymax + 50.F);
    for (int k = 0; k < 10; ++k) {
        found += static_cast<int>(compare(g, px(rng), py(rng), what + ", scattered"));
    }
    return found;
}

TEST(Newt1d, StraightGrid) {
    // A regular grid along x with 50 m steps, as SWAN builds it, all wet or
    // with dry points.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const double wet : {1.0, 0.7}) {
        for (int mxc = 1; mxc <= 12; ++mxc) {
            Grid g;
            g.mxc = mxc;
            g.kgrpnt = differential::random_kgrpnt(rng, mxc, 1, wet);
            for (int ix = 1; ix <= mxc; ++ix) {
                g.xcgrid.push_back(50.F * static_cast<float>(ix - 1));
                g.ycgrid.push_back(0.F);
            }
            compare_points(rng, g, "straight");
            for (const float xp : {-0.F, 0.F, 25.F, 49.999F, 50.F, 275.5F, 550.F, 551.F}) {
                compare(g, xp, 0.F, "on the axis");
                compare(g, xp, -120.F, "off the axis");
            }
        }
    }
}

TEST(Newt1d, CurvedGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int found = 0;
    int missed = 0;
    for (int mxc = 2; mxc <= 14; ++mxc) {
        for (const int myc : {1, 2}) {
            for (const double wet : {1.0, 0.8, 0.5}) {
                const Grid g = polyline(rng, mxc, myc, 40., 20., 300., wet);
                const int n = compare_points(rng, g, "curved");
                found += n;
                missed += (g.mxc * 4) + 9 - n;
            }
        }
    }
    EXPECT_GT(found, 500);
    EXPECT_GT(missed, 500);
}

TEST(Newt1d, GridsThatDoubleBack) {
    // Sharp turns put a point's projection on several steps; NEWT1D takes
    // the first.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int mxc = 3; mxc <= 12; ++mxc) {
        for (const double wet : {1.0, 0.8}) {
            const Grid g = polyline(rng, mxc, 1, 170., 0.5, 3., wet);
            compare_points(rng, g, "doubling back");
        }
    }
}

TEST(Newt1d, CoincidentPoints) {
    // Steps of zero length give RS = 0/0 or x/0, which never lie in [0,1].
    Grid g;
    g.mxc = 6;
    g.xcgrid = {0.F, 10.F, 10.F, 10.F, 20.F, 30.F};
    g.ycgrid = {0.F, 0.F, 0.F, 0.F, 5.F, 5.F};
    g.kgrpnt = {2, 3, 4, 5, 6, 7};
    for (const float xp : {-1.F, 0.F, 5.F, 10.F, 12.F, 20.F, 25.F, 31.F}) {
        for (const float yp : {-3.F, 0.F, 5.F}) {
            compare(g, xp, yp, "coincident");
        }
    }
    g.kgrpnt = {1, 3, 4, 0, 6, 7};
    for (const float xp : {-1.F, 0.F, 5.F, 10.F, 12.F, 20.F, 25.F, 31.F}) {
        compare(g, xp, 0.F, "coincident with dry points");
    }
}

}  // namespace
}  // namespace barracuda::swan
