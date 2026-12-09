// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINPGR against the reference, after INPGRID and the quantity:
// - the corpus's three INPGRID commands, after the CGRID frame;
// - every quantity SWREAD passes, with the second grid of a vector field;
// - regular grids by position and by name, with the default type, the
//   angles that NINT rounds both ways, spherical coordinates, values kept
//   from before, a missing or zero mesh count, one dimension, two grids on
//   one line and the test output;
// - curvilinear grids with their defaults, staggering and the extent of the
//   computational grid, and unstructured grids;
// - nonstationary fields: both time codings, periods that are and are not a
//   multiple of the interval, the default end, stationary mode and the
//   quantities that cannot vary in time;
// - each combination of grid types SWAN refuses.
//
// MIP of a new frame stays undefined in SWAN; the comparison takes the
// port's zero for it.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <string>

#include "fortran/io.hpp"
#include "input/sinpgr.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void sinpgr_(const int* igrid1, const int* igrid2, const char* snameg,
                        std::size_t snameg_len);

namespace barracuda::swan {
namespace {

struct Grid {
    // The rest of the command, which neither side opens, so both read it as
    // fort.31.
    std::string input;
    int igrid1 = 1;
    int igrid2 = 0;
    std::string name = "BOTTGRID";
    int calls = 1;
    // Changes to SWAN's defaults before the call.
    std::function<void(model::Modules&)> preset = [](model::Modules&) {};
};

std::string compare(const std::string& label, const Grid& g) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    // SWREAD's PSNAME is CHARACTER*8.
    std::string name = g.name;
    name.resize(8, ' ');

    differential::sides::Case c;
    c.files["fort." + std::to_string(differential::sides::kInputUnit)] = g.input;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        // RDINIT leaves the reader past the end of a line; NWLINE moves it to
        // the start of the next, which is the command file's first.
        m.ocpcomm1.karnr = 0;
        m.ocpcomm1.kar = " ";
        g.preset(m);
    };
    c.reference = [&] {
        differential::store(m);
        for (int call = 0; call < g.calls; ++call) {
            sinpgr_(&g.igrid1, &g.igrid2, name.data(), name.size());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < g.calls; ++call) {
            sinpgr(port_after, io, g.igrid1, g.igrid2, name);
        }
    };
    c.differences = [&] {
        const std::size_t kept = m.outp_data.lops ? m.outp_data.fops.size() : 0;
        for (std::size_t node = kept; node < ref_after.outp_data.fops.size(); ++node) {
            ref_after.outp_data.fops[node].mip = 0;
        }
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(label, c);
}

// The frame CGRID makes for the corpus's outer grid.
void computational_frame(model::Modules& m) {
    model::Opsdat frame;
    frame.pstype = "F";
    frame.psname = "COMPGRID";
    frame.opr(1) = 5000.F;
    frame.opr(2) = 8000.F;
    frame.opr(3) = 5000.F;
    frame.opr(4) = 3000.F;
    frame.opr(5) = -1.754465F;
    frame.opi(1) = 21;
    frame.opi(2) = 13;
    frame.xp.allocate({0});
    frame.yp.allocate({0});
    m.outp_data.fops.assign(1, frame);
    m.outp_data.lops = true;
}

TEST(Sinpgr, Corpus) {
    Grid g;
    g.preset = computational_frame;
    g.input = "REGULAR 5000.00 8000.00 -100.5223 20 12 250.0 250.0 EXCEPTION -999.0\n";
    EXPECT_EQ(compare("outer", g), "");
    g.input = "REGULAR 4971.87 6479.57 -100.5223 30 24 50.0 50.0 EXCEPTION -999.0\n";
    EXPECT_EQ(compare("inner", g), "");
    g.preset = [](model::Modules& m) {
        computational_frame(m);
        m.swcomm3.oned = true;
    };
    g.input = "REGULAR 0.00 0.00 0.0000 80 0 10.0 0.0 EXCEPTION -999.0\n";
    EXPECT_EQ(compare("transect", g), "");
}

TEST(Sinpgr, Quantities) {
    struct Quantity {
        int igrid1;
        int igrid2;
        const char* name;
    };
    const Quantity quantities[] = {{1, 0, "BOTTGRID"},  {2, 3, "VXGRID"},    {2, 0, "VXGRID"},
                                   {3, 0, "VYGRID"},    {4, 0, "FRICGRID"},  {5, 6, "WXGRID"},
                                   {5, 0, "WXGRID"},    {6, 0, "WYGRID"},    {7, 0, "WLEVGRID"},
                                   {10, 0, "ASTDGRID"}, {11, 0, "NPLAGRID"}, {12, 0, "TURBGRID"},
                                   {13, 0, "MUDLGRID"}, {14, 0, "AICEGRID"}, {15, 0, "HICEGRID"},
                                   {16, 0, "HSSGRID"},  {17, 0, "TSSGRID"},  {18, 0, "DSSGRID"}};
    for (const auto& [igrid1, igrid2, name] : quantities) {
        Grid g;
        g.igrid1 = igrid1;
        g.igrid2 = igrid2;
        g.name = name;
        g.input = "REG 10.5 -20.25 30 4 3 5 6 EXC -9\n";
        const std::string label = std::string(name) + "-" + std::to_string(igrid2);
        EXPECT_EQ(compare(label, g), "");
        g.input = "CURV 0.5 -0.5 4 3 EXC -9\n";
        EXPECT_EQ(compare(label + "-curvilinear", g), "");
    }
}

TEST(Sinpgr, Regular) {
    Grid g;
    g.input = "0. 0. 0. 10 5 100. 100.\n";
    EXPECT_EQ(compare("default-type", g), "");
    g.input = "REGULAR XPINP=1 YPINP=2 ALPINP=30 MXINP=4 MYINP=3 DXINP=5 DYINP=6\n";
    EXPECT_EQ(compare("named", g), "");
    g.input = "REG 0 0 0 4 3 5\n";
    EXPECT_EQ(compare("dy-default", g), "");
    g.input = "REG 512345.678 4312345.91 0 4 3 5 6\n";
    EXPECT_EQ(compare("offsets", g), "");
    for (const char* angle :
         {"30", "390", "-200", "180", "540", "-180", "179.99", "0.5", "1000", "-540", "359.999"}) {
        g.input = std::string("REG 0 0 ") + angle + " 4 3 5 6\n";
        EXPECT_EQ(compare(std::string("angle") + angle, g), "");
    }
    g.input = "FOO 0 0 0 4 3 5 6\n";
    EXPECT_EQ(compare("unknown-type", g), "");
    // MXINP and MYINP are required unless set before; DXINP too.
    for (const char* input : {"REG 0 0 0\n", "REG 0 0 0 4\n", "REG 0 0 0 4 3\n", "REG\n",
                              "REG 0 0 0 4 3 5 6 EXC\n", "REG 0 0 0 4 3 5 6 EXC 'x'\n"}) {
        g.input = input;
        EXPECT_EQ(compare(std::string("missing: ") + input, g), "");
    }
    g.preset = [](model::Modules& m) {
        m.swcomm2.mxg(1) = 11;
        m.swcomm2.myg(1) = 6;
        m.swcomm2.dxg(1) = 7.F;
        m.swcomm2.dyg(1) = 8.F;
    };
    g.input = "REG 0 0 0\n";
    EXPECT_EQ(compare("kept", g), "");
    g.preset = [](model::Modules&) {};
    // A zero mesh count leaves the list as it is.
    g.input = "REG 0 0 0 -1 3 5 6\n";
    EXPECT_EQ(compare("mxinp-zero", g), "");
    g.input = "REG 0 0 0 4 -1 5 6\n";
    EXPECT_EQ(compare("myinp-zero", g), "");
    g.calls = 2;
    g.input = "REG 0 0 0 4 3 5 6 EXC -9 REG 1 1 45 3 3 2 2\n";
    EXPECT_EQ(compare("two-grids", g), "");
    g.preset = computational_frame;
    EXPECT_EQ(compare("two-grids-after-frame", g), "");
}

TEST(Sinpgr, Spherical) {
    Grid g;
    g.preset = [](model::Modules& m) { m.swcomm4.kspher = 1; };
    g.input = "REG 5 50 0 4 3 0.1 0.1\n";
    EXPECT_EQ(compare("given", g), "");
    g.input = "REG 5 50 10.5 4 3 0.1\n";
    EXPECT_EQ(compare("rotated", g), "");
    g.input = "REG 5 50\n";
    EXPECT_EQ(compare("no-meshes", g), "");
    g.input = "REG\n";
    EXPECT_EQ(compare("no-origin", g), "");
}

TEST(Sinpgr, OneDimensional) {
    Grid g;
    g.preset = [](model::Modules& m) { m.swcomm3.oned = true; };
    g.input = "REG 0 0 0 80 0 10\n";
    EXPECT_EQ(compare("myinp-zero", g), "");
    g.input = "REG 0 0 0 80 3 10\n";
    EXPECT_EQ(compare("myinp-three", g), "");
    g.input = "REG 0 0 0 80\n";
    EXPECT_EQ(compare("myinp-missing", g), "");
    g.input = "REG 0 0 0 80 0 10 EXC -9\n";
    g.preset = [](model::Modules& m) {
        m.swcomm3.oned = true;
        m.ocpcomm4.itest = 50;
    };
    EXPECT_EQ(compare("test-output", g), "");
}

TEST(Sinpgr, Curvilinear) {
    const auto computational = [](model::Modules& m) {
        m.swcomm2.optg = 3;
        m.swcomm3.mxc = 21;
        m.swcomm3.myc = 13;
        m.swcomm3.mcgrd = 274;
        m.swcomm3.xcgmin = 512.25F;
        m.swcomm3.xcgmax = 6012.75F;
        m.swcomm3.ycgmin = -300.5F;
        m.swcomm3.ycgmax = 2100.F;
    };
    Grid g;
    g.preset = computational;
    g.input = "CURVILINEAR 0.5 0.5 20 12 EXC -99\n";
    EXPECT_EQ(compare("given", g), "");
    g.input = "CURV\n";
    EXPECT_EQ(compare("defaults", g), "");
    g.input = "CURV STAGRY=1 MYINP=5\n";
    EXPECT_EQ(compare("named", g), "");
    g.input = "CURV 0 0 -1 12\n";
    EXPECT_EQ(compare("mxinp-zero", g), "");
    g.preset = [&](model::Modules& m) {
        computational(m);
        m.swcomm3.mcgrd = 1;
        m.swcomm1.xqlen = 17.F;
        m.swcomm1.yqlen = 19.F;
    };
    g.input = "CURV 0 0 20 12\n";
    EXPECT_EQ(compare("one-point", g), "");
    for (const int itest : {50, 0}) {
        g.preset = [&](model::Modules& m) {
            computational(m);
            m.ocpcomm4.itest = itest;
            m.swcomm4.intes = 50 - itest;
        };
        g.input = "CURV 0 0 20 12\n";
        EXPECT_EQ(compare("test-output" + std::to_string(itest), g), "");
        g.input = "REG 1 2 30 4 3 5 6\n";
        EXPECT_EQ(compare("regular-test-output" + std::to_string(itest), g), "");
    }
    g.preset = computational;
    g.igrid1 = 2;
    g.igrid2 = 3;
    g.name = "VXGRID";
    g.input = "CURV 0.5 0.5 20 12 EXC -99 NONSTAT 20200101.000000 1 HR\n";
    EXPECT_EQ(compare("current", g), "");
}

TEST(Sinpgr, Unstructured) {
    const auto mesh = [](model::Modules& m) {
        m.swcomm2.optg = 5;
        m.swangriddata.nvertsg = 25;
    };
    Grid g;
    g.preset = mesh;
    g.input = "UNSTRUCTURED EXC -9\n";
    EXPECT_EQ(compare("bottom", g), "");
    g.igrid1 = 5;
    g.igrid2 = 6;
    g.name = "WXGRID";
    g.input = "UNSTRUC EXC -9 NONSTAT 20200101.000000 1 HR 20200102.000000\n";
    EXPECT_EQ(compare("wind", g), "");
    g.preset = [&](model::Modules& m) {
        mesh(m);
        m.swangriddata.nvertsg = 0;
    };
    g.input = "UNSTRUC\n";
    EXPECT_EQ(compare("no-vertices", g), "");
}

TEST(Sinpgr, Refused) {
    Grid g;
    g.preset = [](model::Modules& m) { m.swcomm3.oned = true; };
    g.input = "CURV 0 0 20 12 EXC -9\n";
    EXPECT_EQ(compare("one-dimensional-curvilinear", g), "");
    g.input = "UNSTRUC EXC -9\n";
    EXPECT_EQ(compare("one-dimensional-unstructured", g), "");
    g.preset = [](model::Modules& m) { m.swcomm2.optg = 5; };
    g.input = "CURV 0 0 20 12 EXC -9\n";
    EXPECT_EQ(compare("curvilinear-on-unstructured", g), "");
    g.preset = [](model::Modules& m) { m.swcomm2.optg = 3; };
    g.input = "UNSTRUC EXC -9\n";
    EXPECT_EQ(compare("unstructured-on-curvilinear", g), "");
}

TEST(Sinpgr, Nonstationary) {
    Grid g;
    g.igrid1 = 5;
    g.igrid2 = 6;
    g.name = "WXGRID";
    g.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    const std::string regular = "REG 0 0 0 4 3 5 6 ";
    // Periods of 24 h, 21 h 3 min, 20 h 58 min and 21 h 6 min with
    // intervals of 1 h and 7 h, and one that ends before it begins.
    for (const char* times :
         {"20200101.000000 1 HR 20200102.000000", "20200101.000000 7 HR 20200102.000000",
          "20200101.000000 7 HR 20200101.210300", "20200101.000000 7 HR 20200101.205800",
          "20200101.000000 7 HR 20200101.210600", "20200102.000000 5 HR 20200101.000000",
          "20200101.000000 30 MIN", "20200101.000000 0.5 DAY 20200103.120000",
          "TBEGINP=20200101.000000 DELTINP=90 SEC TENDINP=20200101.001000"}) {
        g.input = regular + "NONSTAT " + times + "\n";
        EXPECT_EQ(compare(times, g), "");
    }
    g.input = regular + "EXC 0 NONSTAT\n";
    EXPECT_EQ(compare("no-times", g), "");
    g.input = regular + "NONSTAT 20200101.000000\n";
    EXPECT_EQ(compare("no-interval", g), "");
    g.preset = [](model::Modules& m) {
        m.swcomm3.nstatm = 1;
        m.ocpcomm4.itmopt = 4;
    };
    g.input = regular + "NONSTAT 06:00:00 30 MIN 18:00:00\n";
    EXPECT_EQ(compare("hours", g), "");
    const std::string times = regular + "NONSTAT 20200101.000000 1 HR 20200102.000000\n";
    for (const int nstatm : {0, -1}) {
        g.preset = [nstatm](model::Modules& m) { m.swcomm3.nstatm = nstatm; };
        g.input = times;
        EXPECT_EQ(compare("nstatm" + std::to_string(nstatm), g), "");
    }
    // Neither the bottom nor quantity 8 can vary in time.
    g.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    g.igrid2 = 0;
    for (const int igrid1 : {1, 8, 7}) {
        g.igrid1 = igrid1;
        g.input = times;
        EXPECT_EQ(compare("grid" + std::to_string(igrid1), g), "");
    }
}

}  // namespace
}  // namespace barracuda::swan
