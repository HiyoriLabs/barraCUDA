// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanBndStruc against the reference: the output curves along the sides
// and the whole boundary of regular, curvilinear and one-dimensional grids,
// appended to an empty or a filled list of point sets, with boundary points
// left out for exception coordinates or NaN, sides and grids without valid
// points, and the test and trace output.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "boundary/swanbndstruc.hpp"
#include "fortran/io.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanbndstruc_(const float* xcgrid, const float* ycgrid);

namespace barracuda::swan {
namespace {

constexpr float kExceptionX = -99999.F;
constexpr float kExceptionY = -88888.F;

struct Exception {
    int ix;
    int iy;
    // In the x coordinate, else in the y coordinate.
    bool in_x = true;
    // NaN rather than the exception value.
    bool nan = false;
};

struct Grid {
    int mxc = 5;
    int myc = 4;
    std::vector<Exception> exceptions;
    // Every point an exception value.
    bool all_exceptions = false;
    int itest = 0;
    bool trace = false;
    // A point set in the list already.
    bool filled_list = false;
};

std::string compare(const std::string& name, const Grid& g) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const auto size = static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(g.myc);
    std::vector<float> xcgrid(size);
    std::vector<float> ycgrid(size);
    std::size_t nodes_before = 0;

    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.swcomm3.mxc = g.mxc;
        m.swcomm3.myc = g.myc;
        m.swcomm1.ovexcv(1) = kExceptionX;
        m.swcomm1.ovexcv(2) = kExceptionY;
        m.ocpcomm4.itest = g.itest;
        m.ocpcomm4.prtest = 34;
        if (g.trace) {
            m.ocpcomm4.ltrace = true;
            m.ocpcomm4.itrace = 1;
        }
        if (g.filled_list) {
            model::Opsdat points;
            points.psname = "P1";
            points.pstype = "P";
            points.mip = 2;
            points.xp.allocate({2}, 1.5F);
            points.yp.allocate({2}, -2.5F);
            m.outp_data.fops.assign(1, points);
            m.outp_data.lops = true;
        }
        nodes_before = m.outp_data.lops ? m.outp_data.fops.size() : 0;
        for (int iy = 1; iy <= g.myc; ++iy) {
            for (int ix = 1; ix <= g.mxc; ++ix) {
                const auto at = static_cast<std::size_t>(((iy - 1) * g.mxc) + ix - 1);
                const float fx = static_cast<float>(ix);
                const float fy = static_cast<float>(iy);
                xcgrid[at] = g.all_exceptions ? kExceptionX : (100.3F * fx) + (7.1F * fy * fy);
                ycgrid[at] = (51.7F * fy) - (3.9F * fx);
            }
        }
        for (const Exception& e : g.exceptions) {
            const auto at = static_cast<std::size_t>(((e.iy - 1) * g.mxc) + e.ix - 1);
            const float value = e.nan ? std::numeric_limits<float>::quiet_NaN()
                                      : (e.in_x ? kExceptionX : kExceptionY);
            (e.in_x ? xcgrid : ycgrid)[at] = value;
        }
    };
    c.reference = [&] {
        differential::store(m);
        swanbndstruc_(xcgrid.data(), ycgrid.data());
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swanbndstruc(port_after, io, xcgrid.data(), ycgrid.data());
    };
    c.differences = [&] {
        // The reference allocates the new nodes without defining OPI and
        // OPR, so these are not compared.
        auto& added = ref_after.outp_data.fops;
        for (std::size_t i = nodes_before;
             i < std::min(added.size(), port_after.outp_data.fops.size()); ++i) {
            added[i].opi = port_after.outp_data.fops[i].opi;
            added[i].opr = port_after.outp_data.fops[i].opr;
        }
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

TEST(SwanBndStruc, EmptyList) {
    Grid g;
    EXPECT_EQ(compare("regular", g), "");
    g.itest = 10;
    g.mxc = 2;
    g.myc = 7;
    EXPECT_EQ(compare("test-output", g), "");
    g.trace = true;
    EXPECT_EQ(compare("trace", g), "");
}

TEST(SwanBndStruc, FilledList) {
    Grid g;
    g.filled_list = true;
    g.itest = 10;
    EXPECT_EQ(compare("appended", g), "");
}

TEST(SwanBndStruc, OneDimensionalGrid) {
    Grid g;
    g.mxc = 6;
    g.myc = 1;
    EXPECT_EQ(compare("one-row", g), "");
    g.mxc = 1;
    g.myc = 3;
    EXPECT_EQ(compare("one-column", g), "");
}

TEST(SwanBndStruc, ExceptionPoints) {
    Grid g;
    // Corners, the middle of sides, a y exception, NaN, and an interior
    // point, which is not on the boundary.
    g.exceptions = {{.ix = 1, .iy = 1},
                    {.ix = 5, .iy = 4},
                    {.ix = 3, .iy = 1, .in_x = false},
                    {.ix = 5, .iy = 2, .nan = true},
                    {.ix = 1, .iy = 3, .in_x = false, .nan = true},
                    {.ix = 3, .iy = 2}};
    g.itest = 10;
    EXPECT_EQ(compare("scattered", g), "");
}

TEST(SwanBndStruc, SideWithoutPoints) {
    // The first side, the longest, keeps its arrays for the other sides.
    Grid g;
    g.mxc = 6;
    g.myc = 4;
    for (int ix = 1; ix <= g.mxc; ++ix) {
        g.exceptions.push_back({.ix = ix, .iy = 1});
    }
    g.itest = 10;
    EXPECT_EQ(compare("first-side", g), "");
    // The third side, which leaves the first of the fourth side's points out
    // too.
    g.exceptions.clear();
    for (int ix = 1; ix <= g.mxc; ++ix) {
        g.exceptions.push_back({.ix = ix, .iy = g.myc, .in_x = false});
    }
    EXPECT_EQ(compare("third-side", g), "");
}

TEST(SwanBndStruc, GridWithoutPoints) {
    Grid g;
    g.all_exceptions = true;
    EXPECT_EQ(compare("all-exceptions", g), "");
    g.filled_list = true;
    EXPECT_EQ(compare("filled-list", g), "");
}

}  // namespace
}  // namespace barracuda::swan
