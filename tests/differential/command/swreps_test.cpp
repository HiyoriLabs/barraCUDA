// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREPS against the reference, called as SWREAD calls it, command after
// command in one session, so that the sets of output locations build up as
// in a run: GROUP and SUBGRID on regular and curvilinear grids, with the
// optional SUBGRID keyword, named data, lower case and corners on the grid's
// edges; keywords that SWREPS does not know, abbreviated too far; GROUP's
// corner checks, a missing corner, a name that is too long or missing, an
// unstructured grid, and FRAME, GROUP, RAY, ISOLINE and NGRID in a 1D run;
// FRAME with its defaults and in spherical coordinates; CURVE with its
// segments and wrong counts; POINTS in the command and from a file, with
// errors in the file and no points; RAY; ISOLINE at depths and bottom
// levels, with and without a varying water level, and with missing or
// wrong ray sets; NGRID on regular and curvilinear grids, and NGRID
// UNSTRUCTURED from Triangle's files, with and without an attribute, without
// markers or boundary vertices, and with errors in the file, and from
// Easymesh's files where SWAN's undefined arrays don't show: empty, or with
// an early end; with trace and test output. A CURVE or RAY of one point and
// an ISOLINE without points free SWAN's undefined TMP.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/swreps.hpp"
#include "session.hpp"

extern "C" void swreps_(int* found, float* botlev, float* watlev);

namespace barracuda::swan {
namespace {

using differential::command::command_lines;

// A regular computational grid of 20 by 10 meshes, turned 30 degrees.
void regular(model::Modules& m) {
    m.swcomm2.optg = 1;
    m.m_parall.mxcgl = 21;
    m.m_parall.mycgl = 11;
    m.swcomm3.xpc = 1000.F;
    m.swcomm3.ypc = -250.F;
    m.swcomm3.alpc = 0.5235988F;
    m.swcomm3.cospc = 0.8660254F;
    m.swcomm3.sinpc = 0.5F;
    m.swcomm3.dx = 50.F;
    m.swcomm3.dy = 37.5F;
}

// A curvilinear computational grid of 12 by 8 meshes.
void curvilinear(model::Modules& m) {
    m.swcomm2.optg = 3;
    m.m_parall.mxcgl = 13;
    m.m_parall.mycgl = 9;
}

// An unstructured computational grid, whose first vertex, at (1000, 500),
// SwanReadGrid made the origin.
void unstructured(model::Modules& m) {
    m.swcomm2.optg = 5;
    m.swcomm2.lxoffs = true;
    m.swcomm2.xoffs = 1000.F;
    m.swcomm2.yoffs = 500.F;
}

// A vertex of an Easymesh .n file, read with FORMAT (6X,2E22.15,I3), at
// (0, 0) with no marker: SWAN writes it before its arrays, where only zeros
// leave malloc's headers as they were.
constexpr std::string_view kEasymeshZero =
    "     0 0.000000000000000E+00 0.000000000000000E+00  0\n";

// The bottom and water levels on an input grid of 7 by 5 points, 100 m
// apart from the origin: the bottom deepens from 2 m eastward by about 3 m
// and northward by 0.27 m a mesh, unevenly, and the water level rises
// northward.
constexpr int kMxg = 7;
constexpr int kMyg = 5;

struct Levels {
    std::vector<float> bottom = std::vector<float>(static_cast<std::size_t>(kMxg) * kMyg);
    std::vector<float> water = std::vector<float>(static_cast<std::size_t>(kMxg) * kMyg);

    Levels() {
        std::size_t k = 0;
        for (int iy = 0; iy < kMyg; ++iy) {
            for (int ix = 0; ix < kMxg; ++ix, ++k) {
                bottom[k] = 2.F + 3.1F * static_cast<float>(ix) + 0.27F * static_cast<float>(iy) +
                            0.13F * static_cast<float>((7 * ix + 3 * iy) % 5);
                water[k] = 0.5F * static_cast<float>(iy);
            }
        }
    }
};

// The regular grid with the input grids of the bottom (1) and the water
// level (7).
void input_grids(model::Modules& m) {
    regular(m);
    auto& c2 = m.swcomm2;
    for (const int igrid : {1, 7}) {
        c2.igtype(igrid) = 1;
        c2.xpg(igrid) = 0.F;
        c2.ypg(igrid) = 0.F;
        c2.cospg(igrid) = 1.F;
        c2.sinpg(igrid) = 0.F;
        c2.dxg(igrid) = 100.F;
        c2.dyg(igrid) = 100.F;
        c2.mxg(igrid) = kMxg;
        c2.myg(igrid) = kMyg;
    }
}

class Swreps : public differential::command::SessionTest {
protected:
    // Reads the commands, one a line, as SWREAD does, with the files given
    // in the working directory.
    void expect_reads(std::string input, std::string_view what,
                      std::function<void(model::Modules&)> setup = regular,
                      std::map<std::string, std::string> files = {}) {
        auto session = command_lines(
            std::move(input), std::move(setup),
            [](int& found) {
                Levels levels;
                swreps_(&found, levels.bottom.data(), levels.water.data());
            },
            [](model::Modules& m, fortran::Io& io, bool& found) {
                Levels levels;
                swreps(m, io, found, levels.bottom.data(), levels.water.data());
            });
        session.files = std::move(files);
        expect_same(session, what);
    }
};

TEST_F(Swreps, Group) {
    expect_reads(
        "GROUP 'whole' SUBGRID 0 20 0 10\n"
        "GROUP 'row' 3 7 2 2\n"
        "SUBGRID 'column' 5 5 4 10\n"
        "SUBG 'point' 20 20 0 0\n"
        "group 'lower' subgrid 1 2 3 4\n"
        "GROUP SNAME='named' IY2=6 IX1=2 IX2=9 IY1=1\n",
        "GROUP and SUBGRID on a regular grid");
    expect_reads(
        "GROUP 'curvi' 0 12 0 8\n"
        "SUBGRID 'part' 2 2 5 7\n",
        "GROUP and SUBGRID on a curvilinear grid", curvilinear);
}

TEST_F(Swreps, Unknown) {
    expect_reads(
        "QQQ 'name' 1 2\n"
        "GRO 'g' 0 1 0 1\n"
        "SUB 's' 0 1 0 1\n"
        "FR 'f'\n"
        "CUR 'c'\n"
        "POI 'p'\n"
        "RA 'r'\n"
        "IS 'i'\n"
        "NG 'n'\n"
        "BLOCK 'COMPGRID' NOHEAD 'f' HSIGN\n",
        "keywords SWREPS does not know, abbreviated too far");
}

TEST_F(Swreps, GroupErrors) {
    expect_reads(
        "GROUP 'right' 0 21 0 10\n"
        "GROUP 'top' 0 20 0 11\n"
        "GROUP 'left' -1 3 0 1\n"
        "GROUP 'bottom' 0 3 -2 1\n"
        "GROUP 'xorder' 5 4 0 1\n"
        "GROUP 'yorder' 0 1 6 5\n",
        "corners off the grid or in the wrong order");
    expect_reads("GROUP 'short' 0 1\n", "a corner missing");
    expect_reads(
        "GROUP 'eightchr' 0 1 0 1\n"
        "GROUP 'ninechars' 0 1 0 1\n"
        "SUBGRID 'muchtoolongname' 0 1 0 1\n",
        "names of 8 characters and more");
    expect_reads("GROUP 0 1 0 1\n", "no name");
    expect_reads("GROUP 'unstr' 0 1 0 1\n", "an unstructured grid", [](model::Modules& m) {
        regular(m);
        m.swcomm2.optg = 5;
    });
}

TEST_F(Swreps, OneD) {
    expect_reads(
        "FRAME 'f' 0. 0. 0. 100. 100.\n"
        "GROUP 'g' 0 1 0 0\n"
        "RAY 'r' 0. 0. 10. 0.\n"
        "ISOLINE 'i' 'r' DEPTH 5.\n"
        "NGRID 'n' 0. 0. 0. 100. 100.\n",
        "commands a 1D run does not allow", [](model::Modules& m) {
            regular(m);
            m.swcomm3.oned = true;
        });
}

TEST_F(Swreps, Frame) {
    expect_reads(
        "FRAME 'fr' 100. 200. 30. 1000. 500. 10 5\n"
        "FRAME 'defaults' 0. 0. 0. 100. 100.\n"
        "FRA 'turned' 50. -50. 400. 250. 125. 3 4\n"
        "frame 'lower' 1. 2. -45. 10. 20. 1 1\n"
        "FRAME SNAME='named' XPFR=5. YPFR=6. ALPFR=0. XLENFR=7. YLENFR=8.\n"
        "FRAME 'fr2long0' 0. 0. 0. 1. 1.\n"
        "FRAME 'missing' 0. 0.\n",
        "FRAME with its options, defaults and errors");
    expect_reads(
        "FRAME 'sph' 170. -40. 0. 2. 1. 4 2\n"
        "FRAME 'turned' 170. -40. 10. 2. 1.\n",
        "FRAME in spherical coordinates", [](model::Modules& m) {
            regular(m);
            m.swcomm4.kspher = 1;
        });
}

TEST_F(Swreps, Curve) {
    expect_reads(
        "CURVE 'cur' 0. 0. 5 100. 0. 3 170. 50.\n"
        "CURV 'single' 10. 10. 1 20. 30.\n"
        "CURVE 'many' -5. 7. 3 10. 0. 7 33.3 -12.7 1 34. -12.\n"
        "curve 'lower' 1. 1. 2 2. 2.\n"
        "CURVE 'negint' 0. 0. -2 10. 10.\n"
        "CURVE 'zeroint' 0. 0. 0 10. 10. 2 20. 0.\n",
        "CURVE with segments, and wrong counts");
    expect_reads("CURVE 'cur' 0. 0. 3 100. 10. 2 100. 50.\n", "CURVE with test output",
                 [](model::Modules& m) {
                     regular(m);
                     m.swcomm4.intes = 50;
                 });
}

TEST_F(Swreps, Points) {
    expect_reads(
        "POINTS 'pts' 10. 20. 30. 40. 1000. -250.\n"
        "POIN 'one' 5. 5.\n"
        "points 'lower' 1. 2. 3. 4.\n"
        "POINTS 'pts2long' 1. 1.\n",
        "POINTS in the command");
    expect_reads("POINTS 'none'\n", "POINTS without points");
    expect_reads(
        "POINTS 'file' FILE 'pts.dat'\n"
        "POINTS 'two' FILE 'two.dat'\n",
        "POINTS from files", regular,
        {{"pts.dat", "10. 20.\n30. 40.\n  1000.5 -250.25\n"}, {"two.dat", "1 2\n3 4\n"}});
    expect_reads("POINTS 'bad' FILE 'bad.dat'\n", "POINTS from a file with an error", regular,
                 {{"bad.dat", "10. 20.\nx y\n"}});
    expect_reads("POINTS 'gone' FILE 'missing.dat'\n", "POINTS from a file that does not exist");
}

TEST_F(Swreps, Ray) {
    expect_reads(
        "RAY 'ray' 0. 0. 0. 400. 7 537.3 70. 433.7 430.\n"
        "RAY 'two' 0. 100. 600. 100. 1 0. 300. 600. 300. 7 10. 350. 590. 330.\n"
        "RAY 'zero' 0. 0. 0. 10. 0 5. 0. 5. 10.\n",
        "RAY with segments and a wrong count");
}

TEST_F(Swreps, Isoline) {
    expect_reads(
        "RAY 'rays' 0. 50. 600. 50. 3 0. 350. 590. 370.\n"
        "ISOLINE 'iso' 'rays' DEPTH 9.3\n"
        "ISO 'bot' 'rays' BOTTOM 5.7\n"
        "ISOLINE 'deflt' 'rays' 12.5\n"
        "ISOLINE 'noray' 'other' DEPTH 5.\n"
        "GROUP 'grp' 0 1 0 1\n"
        "ISOLINE 'notray' 'grp' DEPTH 5.\n",
        "ISOLINE at depths and bottom levels, and with wrong rays", input_grids);
    expect_reads(
        "RAY 'rays' 0. 50. 600. 50. 2 0. 350. 600. 350.\n"
        "ISOLINE 'iso' 'rays' DEPTH 9.\n",
        "ISOLINE with a water level that varies", [](model::Modules& m) {
            input_grids(m);
            m.swcomm2.leds(7) = 2;
            m.swcomm3.wlev = 0.75F;
            m.swcomm2.dyndep = true;
        });
    expect_reads(
        "RAY 'rays' 0. 50. 600. 50. 2 0. 350. 600. 350.\n"
        "ISOLINE 'iso' 'rays' DEPTH 9.\n",
        "ISOLINE with scan output", [](model::Modules& m) {
            input_grids(m);
            m.ocpcomm4.itest = 160;
        });
    // READXY makes the first point read, (0,50), the origin. The first RAY's
    // rays, 433.333313 m long, get 8 steps, and would get 7 if SIRAY divided
    // first in 1.5*RAYLEN/DSTEP. The second RAY's first ray ends on the
    // input grid's point (1,1), whose bottom level, 5.36999989 in single
    // precision, the isoline takes.
    expect_reads(
        "RAY 'long' 0. 50. 433.333313 50. 1 0. 250. 433.333313 250.\n"
        "ISOLINE 'steps' 'long' BOTTOM 9.\n"
        "RAY 'onto' 200. 150. 100. 150. 1 200. 350. 100. 350.\n"
        "ISOLINE 'exact' 'onto' BOTTOM 5.36999989\n",
        "ISOLINE on rays whose steps round down, and through a scan point at its level",
        [](model::Modules& m) {
            input_grids(m);
            m.ocpcomm4.itest = 160;
        });
}

TEST_F(Swreps, Ngrid) {
    expect_reads(
        "NGRID 'nest' 100. 100. 0. 500. 300. 10 6\n"
        "NGR 'turned' 100. 100. 30. 500. 300.\n"
        "NGRID 'neg' 0. 0. -400. 200. 100. 2 2\n"
        "ngrid 'lower' 1. 1. 0. 10. 10. 1 1\n",
        "NGRID on a regular grid");
    expect_reads("NGRID 'nest' 10. 10. 15. 30. 20.\n", "NGRID on a curvilinear grid",
                 [](model::Modules& m) {
                     curvilinear(m);
                     m.swcomm3.xclen = 120.F;
                     m.swcomm3.yclen = 80.F;
                 });
}

TEST_F(Swreps, NgridUnstructured) {
    expect_reads(
        "NGRID 'nest' UNSTRUCTURED TRIANGLE 'nest'\n"
        "NGRID 'attr' UNSTRUC 'attr'\n",
        "NGRID UNSTRUCTURED of Triangle", unstructured,
        {{"nest.node",
          "6 2 0 1\n1 1000. 500. 1\n2 1100. 500. 0\n3 1200.5 520.25 2\n4 1000. 600. 3\n"
          "5 1100. 600. 0\n6 1200. 600. 1\n"},
         {"attr.node", "3 2 2 1\n1 1000. 500. 7.5 1\n2 1100. 500. 7.5 0\n3 1200. 500. 7.5 2\n"}});
    expect_reads("NGRID 'nest' UNSTRUCTURED TRIANGLE 'nest'\n",
                 "NGRID UNSTRUCTURED without boundary markers", unstructured,
                 {{"nest.node", "2 2 0 0\n1 0. 0. 1\n2 1. 1. 1\n"}});
    expect_reads("NGRID 'nest' UNSTRUCTURED 'nest'\n",
                 "NGRID UNSTRUCTURED without boundary vertices", unstructured,
                 {{"nest.node", "2 2 0 1\n1 0. 0. 0\n2 1. 1. 0\n"}});
    expect_reads("NGRID 'nest' UNSTRUCTURED 'nest'\n", "NGRID UNSTRUCTURED at an early end",
                 unstructured, {{"nest.node", "3 2 0 1\n1 0. 0. 1\n"}});
    expect_reads("NGRID 'nest' UNSTRUCTURED 'nest'\n", "NGRID UNSTRUCTURED with a bad marker",
                 unstructured, {{"nest.node", "3 2 0 1\n1 0. 0. x\n"}});
    expect_reads("NGRID 'nest' UNSTRUCTURED EASYMESH 'nest'\n",
                 "NGRID UNSTRUCTURED of Easymesh, empty", unstructured, {{"nest.n", "0\n"}});
    expect_reads("NGRID 'nest' UNSTRUCTURED EASY 'nest'\n",
                 "NGRID UNSTRUCTURED of Easymesh at an early end", unstructured,
                 {{"nest.n", "3\n" + std::string(kEasymeshZero) + std::string(kEasymeshZero)}});
}

TEST_F(Swreps, TraceAndTest) {
    expect_reads(
        "GROUP 'traced' 1 2 3 4\n"
        "SUBGRID 'single' 4 4 2 2\n"
        "QQQ\n",
        "with trace and test output", [](model::Modules& m) {
            regular(m);
            m.ocpcomm4.itrace = 3;
            m.ocpcomm4.ltrace = true;
            m.ocpcomm4.itest = 20;
        });
    expect_reads("GROUP 'intes' 1 2 3 4\n", "with INTES 10", [](model::Modules& m) {
        regular(m);
        m.swcomm4.intes = 10;
    });
}

}  // namespace
}  // namespace barracuda::swan
