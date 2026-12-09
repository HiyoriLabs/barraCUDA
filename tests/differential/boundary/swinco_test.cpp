// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINCO against the reference: the default initial wave field
// - on structured grids, 2-D and 1-D, whose points on the grid's edges and
//   next to dry points it leaves alone;
// - with a uniform wind: one that gives the dimensionless height and period
//   of Kahma and Calkoen, one over so long a fetch that they reach the
//   limits of Pierson-Moskowitz, one so weak that the height is under 0.05 m,
//   which sets the period to 2 s, and none;
// - with a wind field: winds of up to 40 m/s, calm points, a wind along y
//   alone, and winds just above and below 1e-10 m/s;
// - on Cartesian and spherical coordinates, with the fetch from the global
//   grid or from the global count of vertices;
// - on a full circle of directions and on a sector;
// - on an unstructured grid, at the vertices that its marks select;
// - and the test output: the fetch at ITEST 60 or with test points, and
//   the parameters at each test point.

#include <gtest/gtest.h>

#include <cstddef>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "boundary/swinco.hpp"
#include "fortran/io.hpp"
#include "grid/ssfill.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void swinco_(float* ac2, float* compda, float* xcgrid, float* ycgrid, int* kgrpnt,
                        float* spcdir, float* spcsig, int* xytst);

namespace barracuda::swan {
namespace {

constexpr int kPrintUnit = 53;
constexpr int kMsc = 24;
// COMPDA's columns, of which the wind's two are read.
constexpr int kMcmvar = 5;
constexpr int kJwx2 = 2;
constexpr int kJwy2 = 4;

// A grid: KGRPNT with IX running fastest, 1 at dry points, and the number
// of points it indexes.
struct Grid {
    int mxc = 0;
    int myc = 0;
    std::vector<int> kgrpnt{};
    int mcgrd = 0;
};

// An mxc x myc structured grid, numbered from 2, with dry points at dry.
Grid structured(int mxc, int myc, const std::vector<std::pair<int, int>>& dry) {
    Grid g{.mxc = mxc, .myc = myc, .kgrpnt = {}, .mcgrd = 1};
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            bool wet = true;
            for (const auto& [dx, dy] : dry) {
                wet = wet && !(dx == ix && dy == iy);
            }
            g.kgrpnt.push_back(wet ? ++g.mcgrd : 1);
        }
    }
    return g;
}

struct Case {
    const char* label = "";
    Grid grid{};
    bool oned = false;
    int kspher = 0;
    float xclen = 5000.F;
    float yclen = 4000.F;
    int nvertsg = 0;
    // A uniform wind, or with varwi the wind field that wind gives at each
    // point: (WX, WY) of point INX.
    float u10 = 0.F;
    float wdip = 0.F;
    bool varwi = false;
    std::vector<std::pair<float, float>> wind{};
    bool fulcir = true;
    int itest = 0;
    // The test points: (IX, IY) pairs, or vertices of an unstructured grid.
    std::vector<int> xytst{};
    int nptst = 0;
    // An unstructured grid's vertex marks; empty for a structured grid.
    std::vector<int> vmark{};
    int excmark = 0;
};

// (WX, WY) at points, by their index INX.
using Winds = std::vector<std::pair<int, std::pair<float, float>>>;

// Random winds of up to 40 m/s at the points of g, then those of special.
std::vector<std::pair<float, float>> winds(const Grid& g, const Winds& special) {
    std::mt19937 random(20261202);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same winds every run
    std::uniform_real_distribution<float> component(-28.F, 28.F);
    std::vector<std::pair<float, float>> wind(static_cast<std::size_t>(g.mcgrd));
    for (auto& [wx, wy] : wind) {
        wx = component(random);
        wy = component(random);
    }
    for (const auto& [inx, value] : special) {
        wind[static_cast<std::size_t>(inx - 1)] = value;
    }
    return wind;
}

// Runs SWINCO on both sides and compares AC2, the module state and what
// both print, which it returns.
std::string check(const Case& c, differential::PrintUnit& print) {
    constexpr float pi = std::numbers::pi_v<float>;
    const Grid& g = c.grid;
    const bool unstructured = !c.vmark.empty();
    model::Modules m{};
    model::Swcomm3& c3 = m.swcomm3;
    model::Swcomm4& c4 = m.swcomm4;
    c3.pi = pi;
    c3.pi2 = 2.F * pi;
    c3.grav = 9.81F;
    c3.degrad = pi / 180.F;
    c3.dnorth = 90.F;
    c3.fulcir = c.fulcir;
    c3.msc = kMsc;
    c3.slow = 2.F * pi * 0.04F;
    c3.shig = 2.F * pi * 1.F;
    if (c.fulcir) {
        c3.mdc = 36;
        c3.spdir1 = 0.F;
        c3.ddir = (2.F * pi) / 36.F;
    } else {
        c3.mdc = 19;
        c3.spdir1 = 0.F;
        c3.ddir = (0.5F * pi) / 18.F;
    }
    c3.pwtail(1) = 4.F;
    c3.pshape(1) = 3.3F;
    c3.pshape(2) = 0.1F;
    m.swcomm2.optg = unstructured ? 5 : 1;
    m.ocpcomm4.printf = kPrintUnit;
    m.ocpcomm4.prtest = kPrintUnit;
    m.ocpcomm4.maxerr = 3;

    fortran::Io& io = print.io();
    std::vector<float> spcsig(static_cast<std::size_t>(kMsc));
    std::vector<float> spcdir(static_cast<std::size_t>(c3.mdc) * 6);
    ssfill(m, io, spcsig.data(), spcdir.data());

    c3.mxc = g.mxc;
    c3.myc = g.myc;
    c3.mcgrd = g.mcgrd;
    c3.mcmvar = kMcmvar;
    c3.jwx2 = kJwx2;
    c3.jwy2 = kJwy2;
    c3.oned = c.oned;
    c3.xclen = c.xclen;
    c3.yclen = c.yclen;
    c3.ycgmin = 51.2F;
    c3.ycgmax = 51.9F;
    m.swcomm2.yoffs = 0.25F;
    c4.kspher = c.kspher;
    c4.lendeg = 2.E7F / 180.F;
    c3.u10 = c.u10;
    c3.wdip = c.wdip;
    m.swcomm2.varwi = c.varwi;
    m.m_parall.mxcgl = g.mxc;
    m.m_parall.mycgl = g.myc;
    m.ocpcomm4.itest = c.itest;
    c4.nptst = c.nptst;
    // What SWINCO sets, from values it should overwrite.
    c4.testfl = true;
    for (int k = 1; k <= 4; ++k) {
        c3.spparm(k) = -1.F;
    }
    model::SwanGriddata& gd = m.swangriddata;
    gd.nvertsg = c.nvertsg;
    if (unstructured) {
        gd.nverts = static_cast<int>(c.vmark.size());
        gd.excmark = c.excmark;
        gd.vmark.allocate({gd.nverts});
        gd.xcugrd.allocate({gd.nverts});
        gd.ycugrd.allocate({gd.nverts});
        for (int i = 1; i <= gd.nverts; ++i) {
            gd.vmark(i) = c.vmark[static_cast<std::size_t>(i - 1)];
            gd.xcugrd(i) = 100.F * static_cast<float>(i);
            gd.ycugrd(i) = 250.F - (30.F * static_cast<float>(i));
        }
    }
    differential::store(m);

    const auto size = [](int n) { return static_cast<std::size_t>(n); };
    std::vector<float> compda(size(g.mcgrd) * kMcmvar, 0.F);
    for (std::size_t i = 0; i < compda.size(); ++i) {
        compda[i] = 0.5F + (0.01F * static_cast<float>(i));
    }
    for (std::size_t i = 0; i < c.wind.size(); ++i) {
        compda[((kJwx2 - 1) * size(g.mcgrd)) + i] = c.wind[i].first;
        compda[((kJwy2 - 1) * size(g.mcgrd)) + i] = c.wind[i].second;
    }
    std::vector<float> xcgrid(size(g.mxc) * size(g.myc));
    std::vector<float> ycgrid(xcgrid.size());
    for (std::size_t i = 0; i < xcgrid.size(); ++i) {
        xcgrid[i] = 1000.F + (75.F * static_cast<float>(i));
        ycgrid[i] = -200.F + (40.F * static_cast<float>(i));
    }
    std::vector<int> kgrpnt = g.kgrpnt;
    std::vector<int> xytst = c.xytst;
    xytst.push_back(0);
    // Values neither side gives, so that the points SWINCO leaves alone show.
    std::vector<float> ac2_port(size(c3.mdc) * kMsc * size(g.mcgrd));
    for (std::size_t i = 0; i < ac2_port.size(); ++i) {
        ac2_port[i] = 0.25F + (0.001F * static_cast<float>(i % 997));
    }
    std::vector<float> ac2_ref = ac2_port;

    swinco(m, io, ac2_port.data(), compda.data(), xcgrid.data(), ycgrid.data(), kgrpnt.data(),
           spcdir.data(), spcsig.data(), xytst.data());
    swinco_(ac2_ref.data(), compda.data(), xcgrid.data(), ycgrid.data(), kgrpnt.data(),
            spcdir.data(), spcsig.data(), xytst.data());

    EXPECT_EQ(differential::mismatches<float>(ac2_port, ac2_ref), "") << c.label;
    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << c.label << ": " << (differences.empty() ? "" : differences[0]);
    const auto [port_text, reference_text] = print.appended();
    EXPECT_EQ(port_text, reference_text) << c.label;
    return port_text;
}

TEST(Swinco, MatchesReference) {
    differential::PrintUnit print(kPrintUnit, "swinco_test", "matches");
    // A dry point inside the grid, whose neighbours SWINCO leaves alone, and
    // one on its edge.
    const Grid grid = structured(7, 6, {{4, 3}, {1, 5}});
    const Grid line = structured(9, 1, {{6, 1}});
    std::vector<Case> cases;
    for (const bool fulcir : {true, false}) {
        cases.push_back(
            {.label = "wind", .grid = grid, .u10 = 12.F, .wdip = 0.7F, .fulcir = fulcir});
        cases.push_back({.label = "long fetch",
                         .grid = grid,
                         .xclen = 5.E6F,
                         .yclen = 4.E6F,
                         .u10 = 12.F,
                         .wdip = -2.1F,
                         .fulcir = fulcir});
        cases.push_back(
            {.label = "weak wind", .grid = grid, .u10 = 2.F, .wdip = 2.5F, .fulcir = fulcir});
        cases.push_back({.label = "no wind", .grid = grid, .fulcir = fulcir});
    }
    // At internal points: calm, a wind along y alone, and winds just above
    // and below 1e-10 m/s.
    const Winds special = {{10, {0.F, 0.F}},
                           {11, {0.F, -7.5F}},
                           {13, {2.E-10F, 0.F}},
                           {14, {5.E-11F, 0.F}},
                           {17, {0.F, 0.F}}};
    cases.push_back(
        {.label = "wind field", .grid = grid, .varwi = true, .wind = winds(grid, special)});
    cases.push_back({.label = "1-D", .grid = line, .oned = true, .u10 = 9.F, .wdip = 3.1F});
    cases.push_back({.label = "1-D wind field",
                     .grid = line,
                     .oned = true,
                     .varwi = true,
                     .wind = winds(line, {{3, {0.F, 0.F}}})});
    cases.push_back({.label = "spherical",
                     .grid = grid,
                     .kspher = 1,
                     .xclen = 0.8F,
                     .yclen = 0.6F,
                     .u10 = 15.F,
                     .wdip = 1.2F});
    cases.push_back(
        {.label = "global vertices", .grid = grid, .nvertsg = 31, .u10 = 12.F, .wdip = 0.7F});
    for (const auto& c : cases) {
        (void)check(c, print);
    }
}

// An unstructured grid: SWINCO sets the vertices marked 0 (internal) or at
// least EXCMARK (exception and ghost vertices), and leaves the others
// (boundaries) alone; the structured loop runs over no point.
TEST(Swinco, UnstructuredGrid) {
    differential::PrintUnit print(kPrintUnit, "swinco_test", "unstructured");
    const std::vector<int> vmark = {0, 1, 0, 2, 3, 4, 0, 1};
    const Grid grid{.mxc = 8, .myc = 1, .kgrpnt = {1, 2, 3, 4, 5, 6, 7, 8}, .mcgrd = 8};
    (void)check({.label = "unstructured",
                 .grid = grid,
                 .nvertsg = 8,
                 .u10 = 10.F,
                 .wdip = 0.4F,
                 .vmark = vmark,
                 .excmark = 3},
                print);
    (void)check({.label = "unstructured wind field",
                 .grid = grid,
                 .nvertsg = 8,
                 .varwi = true,
                 .wind = winds(grid, {{3, {0.F, 0.F}}}),
                 .vmark = vmark,
                 .excmark = 3},
                print);
}

// The test output: the fetch, at ITEST 60 or with test points, and at each
// test point that SWINCO sets the dimensionless fetch and the parameters.
TEST(Swinco, TestOutput) {
    differential::PrintUnit print(kPrintUnit, "swinco_test", "output");
    const Grid grid = structured(7, 6, {{4, 3}});
    std::string printed =
        check({.label = "ITEST 60", .grid = grid, .u10 = 12.F, .wdip = 0.7F, .itest = 60}, print);
    EXPECT_NE(printed.find("test SWINCO, fetch:"), std::string::npos) << printed;
    // A test point SWINCO sets, one by a dry point and one with no wind.
    const Winds calm = {{24, {0.F, 0.F}}};
    printed = check({.label = "test points",
                     .grid = grid,
                     .varwi = true,
                     .wind = winds(grid, calm),
                     .xytst = {2, 2, 3, 3, 3, 4},
                     .nptst = 3},
                    print);
    EXPECT_NE(printed.find("test point "), std::string::npos) << printed;
    const std::vector<int> vmark = {0, 1, 0, 0};
    printed = check({.label = "unstructured test points",
                     .grid = {.mxc = 4, .myc = 1, .kgrpnt = {1, 2, 3, 4}, .mcgrd = 4},
                     .nvertsg = 4,
                     .u10 = 8.F,
                     .wdip = 0.F,
                     .xytst = {3, 2},
                     .nptst = 2,
                     .vmark = vmark,
                     .excmark = 3},
                    print);
    EXPECT_NE(printed.find("test point "), std::string::npos) << printed;
}

}  // namespace
}  // namespace barracuda::swan
