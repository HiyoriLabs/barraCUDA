// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBOUN against the reference, after BOUND, BOUNDSPEC or BOUNDNEST1, on a
// regular grid found by SwanBndStruc on the first call:
// - BOUND SHAPE with every spectral shape, MEAN and PEAK, and both
//   spreading conventions;
// - BOUNDSPEC SIDE on each side and corner direction, counterclockwise and
//   clockwise, on a grid turned and in nautical directions, with the grid's
//   orientation either way, a 1-D grid, and a curvilinear one;
// - BOUNDSPEC SEGMENT IJ, with points off the grid and repeated, and STAT;
// - BOUNDSPEC SEGMENT XY, located by CVMESH: on grid points, between them,
//   just outside the grid on its outline, inside the grid, outside it and in
//   a cell with a dry corner, with offsets, on a regular grid, a turned one,
//   a curvilinear one that the first attempt of CVMESH fails on, and a 1-D
//   one, with the test output of SWBOUN and CVMESH;
// - CONSTANT and VARIABLE boundary values, parametric (with each check of
//   the spreading) or from files, with SEQ, segments too short and
//   lengths past the boundary;
// - BOUNDNEST1 NEST, closed and open, with a nest file;
// - BOUNDNEST2 WAMNEST (BCWAMN) with free, CRAY and WK files, the date's
//   length, the origin given or taken from the first location, Cartesian
//   and spherical coordinates, a grid turned off the locations' axes, dry
//   boundary points, test points and an unknown format keyword;
// - BOUNDNEST3 WW3 (BCWW3N) with formatted and unformatted files, closed
//   and open, Cartesian and spherical coordinates, a missing origin, a
//   file that is not WAVEWATCH III's, one location, test points and
//   missing or unknown keywords;
// - BOUNDNEST2 and 3 on a grid without a bottom;
// - a missing CGRID or bottom, several commands in a row, the test output;
// - the corpus's BOUNDSPEC and BOUNDNEST1 commands, with their files, and
//   for BOUNDNEST1 the heading of the nest file the reference writes.
// And on unstructured grids (meshes.hpp), whose boundary polygons SwanBpntlist
// lists on the first call:
// - BOUNDSPEC SEGMENT XY and IJ along the outer polygon, listed
//   counterclockwise or clockwise, each part walked in BLIST's order or
//   against it, through BLIST's first vertex or not; along an island, and
//   from a vertex to itself;
// - points at interior vertices, outside the grid and in an island's hole,
//   and the index 0, with their messages;
// - BOUNDSPEC SIDE by boundary marker, counterclockwise and clockwise, on
//   the outer polygon and an island, with a marker that no vertex has, and
//   VARIABLE values;
// - BLIST's test output, with BLIST larger than the polygons need, two
//   commands in a row, and the parallel branches as the serial build
//   compiles them.
//
// SWAN leaves OPI and OPR of the point sets SwanBndStruc and SwanBpntlist
// add, and BFILED(6) of a stationary boundary file, undefined; the
// comparison takes the port's values for them. No case leaves a BOUNDSPEC
// without boundary points or an open side, for which SWAN uses undefined
// pointers or indices. On an unstructured grid, a point outside it or the
// index 0 comes only last, and only with MINGSIZ 0: SWAN reads the
// coordinates of vertex -1 or 0, outside XCUGRDGL and YCUGRDGL, for the
// direction of the walk to it, which with MINGSIZ 0 is the same whatever
// they hold; and it reads BLIST and NBPT outside their bounds for a walk from
// such a point or from an interior vertex. No case gives an index past the
// vertices, for which SWAN reads VERT outside its bounds.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "boundary/swboun.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/cgboun.hpp"
#include "grid/meshes.hpp"
#include "support/corpus.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
void swboun_(const float* xcgrid, const float* ycgrid, const int* kgrpnt, const int* xytst,
             const int* kgrbnd);
void swanbpntlist_();
}

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

constexpr int kTestUnit = 34;

struct Grid {
    int mxc = 8;
    int myc = 6;
    float x0 = 0.F;
    float y0 = 0.F;
    float dx = 100.F;
    float dy = 100.F;
    float alpha = 0.F;
    // Dry points, (ix, iy).
    std::vector<std::pair<int, int>> dry;
    // A 1-D grid, which CGBOUN must know of.
    bool oned = false;
    // Where grid point (ix, iy) lies on a curvilinear grid, in place of the
    // regular grid above.
    std::function<std::pair<float, float>(int, int)> at;
};

struct Command {
    // The rest of the command, which neither side opens, so both read it as
    // fort.31.
    std::string input;
    std::map<std::string, std::string> files;
    Grid grid;
    // An unstructured grid in place of the regular one.
    std::optional<meshes::Mesh> mesh;
    std::function<void(model::Modules&)> preset = [](model::Modules&) {};
    int calls = 1;
    // The boundary points the port must find at least, so that a case cannot
    // pass by both sides finding none.
    int min_points = 0;
};

// The grid as CGRID and READINP BOTTOM leave it, with its outline from
// CGBOUN.
void make_grid(model::Modules& m, const Grid& g) {
    model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& ga = m.m_genarr;
    c3.mxc = g.mxc;
    c3.myc = g.myc;
    ga.kgrpnt.allocate({g.mxc, g.myc});
    ga.xcgrid.allocate({g.mxc, g.myc});
    ga.ycgrid.allocate({g.mxc, g.myc});
    int next = 2;
    const float cosa = std::cos(g.alpha);
    const float sina = std::sin(g.alpha);
    for (int iy = 1; iy <= g.myc; ++iy) {
        for (int ix = 1; ix <= g.mxc; ++ix) {
            bool dry = false;
            for (const auto& [dx, dy] : g.dry) {
                dry = dry || (dx == ix && dy == iy);
            }
            ga.kgrpnt(ix, iy) = dry ? 1 : next++;
            if (g.at) {
                std::tie(ga.xcgrid(ix, iy), ga.ycgrid(ix, iy)) = g.at(ix, iy);
                continue;
            }
            const float u = static_cast<float>(ix - 1) * g.dx;
            const float v = static_cast<float>(iy - 1) * g.dy;
            ga.xcgrid(ix, iy) = g.x0 + ((u * cosa) - (v * sina));
            ga.ycgrid(ix, iy) = g.y0 + ((u * sina) + (v * cosa));
        }
    }
    c3.mcgrd = next - 1;
    c3.oned = g.oned;
    m.swcomm3.alpc = g.alpha;
    // The extent of the wet points, as CGINIT finds it, inside which INMESH
    // looks for a point.
    model::MParall& par = m.m_parall;
    par.xclmin = 1.E09F;
    par.yclmin = 1.E09F;
    par.xclmax = -1.E09F;
    par.yclmax = -1.E09F;
    for (int ix = 1; ix <= g.mxc; ++ix) {
        for (int iy = 1; iy <= g.myc; ++iy) {
            if (ga.kgrpnt(ix, iy) > 1) {
                par.xclmin = std::min(par.xclmin, ga.xcgrid(ix, iy));
                par.yclmin = std::min(par.yclmin, ga.ycgrid(ix, iy));
                par.xclmax = std::max(par.xclmax, ga.xcgrid(ix, iy));
                par.yclmax = std::max(par.yclmax, ga.ycgrid(ix, iy));
            }
        }
    }
    ga.kgrbnd.allocate({(4 * g.mxc * g.myc) + 8}, -99);
    ga.xytst.allocate({2}, 0);
    fortran::Io io;
    cgboun(m, io, ga.kgrpnt.data(), ga.kgrbnd.data());
}

// The unstructured grid as READINP UNSTRUCTURED leaves it: its topology from
// the reference, its extent and, in a serial run, its global coordinates as
// its own; its size as SWREAD gives it SWBOUN; and the boundary polygons the
// reference's SwanBpntlist lists, so that both sides start from them.
void make_mesh(model::Modules& m, const meshes::Mesh& mesh) {
    meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
    meshes::reference_topology(m);
    model::SwanGriddata& g = m.swangriddata;
    model::Swcomm3& c3 = m.swcomm3;
    g.nvertsg = g.nverts;
    g.ncellsg = g.ncells;
    g.xcugrdgl = g.xcugrd;
    g.ycugrdgl = g.ycugrd;
    c3.xcgmin = 1.e9F;
    c3.ycgmin = 1.e9F;
    c3.xcgmax = -1.e9F;
    c3.ycgmax = -1.e9F;
    for (int i = 1; i <= g.nverts; ++i) {
        c3.xcgmin = std::min(c3.xcgmin, g.xcugrd(i));
        c3.ycgmin = std::min(c3.ycgmin, g.ycugrd(i));
        c3.xcgmax = std::max(c3.xcgmax, g.xcugrd(i));
        c3.ycgmax = std::max(c3.ycgmax, g.ycugrd(i));
    }
    c3.xclen = c3.xcgmax - c3.xcgmin;
    c3.yclen = c3.ycgmax - c3.ycgmin;
    m.swcomm2.optg = 5;
    c3.mxc = g.nvertsg;
    c3.myc = 1;
    c3.mcgrd = g.nvertsg;
    differential::store(m);
    swanbpntlist_();
    differential::load(m);
    // SwanBpntlist leaves OPI and OPR of its output curves undefined.
    for (model::Opsdat& curve : m.outp_data.fops) {
        curve.opi.fill(0);
        curve.opr.fill(0.F);
    }
    // What the reference wrote while preparing went to init/; the sides
    // write to their own directories.
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    (void)differential::io::reference_close(kTestUnit);
}

std::string compare(const std::string& label, const Command& cmd) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::size_t points_before = 0;
    std::size_t files_before = 0;

    differential::sides::Case c;
    c.files = cmd.files;
    c.files["fort." + std::to_string(differential::sides::kInputUnit)] = cmd.input;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        // RDINIT leaves the reader past the end of a line; NWLINE moves it to
        // the start of the next, which is the command file's first.
        m.ocpcomm1.karnr = 0;
        m.ocpcomm1.kar = " ";
        m.ocpcomm4.prtest = kTestUnit;
        m.swcomm2.lxoffs = true;
        if (cmd.mesh) {
            make_mesh(m, *cmd.mesh);
        } else {
            make_grid(m, cmd.grid);
        }
        cmd.preset(m);
        points_before = m.outp_data.lops ? m.outp_data.fops.size() : 0;
        files_before = m.m_bndspec.lbfils ? m.m_bndspec.fbndfil.size() : 0;
    };
    c.reference = [&] {
        differential::store(m);
        const model::MGenarr& g = m.m_genarr;
        for (int call = 0; call < cmd.calls; ++call) {
            swboun_(g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(), g.xytst.data(),
                    g.kgrbnd.data());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        const model::MGenarr& g = m.m_genarr;
        for (int call = 0; call < cmd.calls; ++call) {
            swboun(port_after, io, g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(),
                   g.xytst.data(), g.kgrbnd.data());
        }
    };
    c.differences = [&] {
        if (cmd.mesh) {
            meshes::defined_topology(port_after, true);
            meshes::defined_topology(ref_after, true);
        }
        auto& sets = ref_after.outp_data.fops;
        const auto& port_sets = port_after.outp_data.fops;
        for (std::size_t i = points_before; i < std::min(sets.size(), port_sets.size()); ++i) {
            sets[i].opi = port_sets[i].opi;
            sets[i].opr = port_sets[i].opr;
        }
        auto& files = ref_after.m_bndspec.fbndfil;
        const auto& port_files = port_after.m_bndspec.fbndfil;
        for (std::size_t i = files_before; i < std::min(files.size(), port_files.size()); ++i) {
            if (files[i].bfiled(1) == 0) {
                files[i].bfiled(6) = port_files[i].bfiled(6);
            }
        }
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (port_after.swcomm2.nbgrpt < cmd.min_points) {
            report += std::format("only {} boundary points\n", port_after.swcomm2.nbgrpt);
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

std::string labelled(const std::string& item, const std::string& comment) {
    std::string text = item;
    text.resize(40, ' ');
    return text + comment + "\n";
}

// The heading of a SWAN spectral file with the given locations, and its
// first spectra, which BCFILE does not read.
std::string spectral_file(const std::vector<std::pair<double, double>>& points, bool time = false) {
    std::string out = labelled("SWAN   1", "Swan standard spectral file, version");
    out += "$   Data produced by SWAN version 41.51\n";
    if (time) {
        out += labelled("TIME", "time-dependent data");
        out += labelled("     1", "time coding option");
    }
    out += labelled("LOCATIONS", "locations in x-y-space");
    out += labelled(std::format("{:6d}", points.size()), "number of locations");
    for (const auto& [x, y] : points) {
        out += std::format("{:15.4f}{:15.4f}\n", x, y);
    }
    out += labelled("AFREQ", "absolute frequencies in Hz");
    out += labelled("    10", "number of frequencies");
    for (int ifre = 0; ifre < 10; ++ifre) {
        out += std::format("{:10.6f}\n", 0.035 * std::pow(1.1, ifre));
    }
    out += labelled("NDIR", "spectral nautical directions in degr");
    out += labelled("    36", "number of directions");
    for (int iang = 0; iang < 36; ++iang) {
        out += std::format("{:10.4f}\n", 10. * iang);
    }
    out += "QUANT\n";
    out += labelled("     1", "number of quantities in table");
    out += labelled("VaDens", "variance densities in m2/Hz/degr");
    out += labelled("m2/Hz/degr", "unit");
    out += labelled("   -0.9900E+02", "exception value");
    return out + "NODATA\n";
}

TEST(Swboun, Shape) {
    Command cmd;
    for (const char* input :
         {"SHAPE\n", "SHAPE JONSWAP 2.5 PEAK DSPR DEGREES\n", "SHAPE PM MEAN DSPR POWER\n",
          "SHAPE BIN\n", "SHAPE GAUSS 0.02 MEAN\n", "SHAPE TMA 3.0 25.\n", "SHAPE JON MEAN\n"}) {
        cmd.input = input;
        EXPECT_EQ(compare(input, cmd), "");
    }
    cmd.preset = [](model::Modules& m) { m.ocpcomm4.itest = 30; };
    cmd.input = "SHAPE TMA GAMMA=3.0 D=25.\n";
    EXPECT_EQ(compare("test-output", cmd), "");
}

TEST(Swboun, Sides) {
    Command cmd;
    cmd.min_points = 6;
    for (const char* side : {"N", "S", "E", "W", "NW", "NE", "SW", "SE"}) {
        cmd.input = std::format("SIDE {} CCW CONSTANT PAR 1.5 10. 270. 15.\n", side);
        EXPECT_EQ(compare(std::string("side-") + side, cmd), "");
        cmd.input = std::format("SIDE {} CLOCKWISE CON PAR 1.5 10. 270. 15.\n", side);
        EXPECT_EQ(compare(std::string("clockwise-") + side, cmd), "");
    }
    cmd.grid.alpha = 0.3F;
    cmd.grid.dry = {{1, 1}, {2, 1}, {8, 6}};
    cmd.min_points = 5;
    cmd.preset = [](model::Modules& m) {
        m.swcomm3.dnorth = 90.F;
        m.swcomm2.cvleft = true;
    };
    for (const char* side : {"N", "W", "SE"}) {
        cmd.input = std::format("SIDE {} CONSTANT PAR 1.5 10. 270. 15.\n", side);
        EXPECT_EQ(compare(std::string("turned-") + side, cmd), "");
    }
    cmd.preset = [](model::Modules& m) {
        m.swcomm3.dnorth = 90.F;
        m.ocpcomm4.itest = 60;
    };
    cmd.grid.dry.clear();
    cmd.input = "SIDE W CCW CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("test-output", cmd), "");
    cmd.grid = Grid();
    cmd.grid.myc = 1;
    cmd.grid.oned = true;
    cmd.preset = [](model::Modules&) {};
    cmd.min_points = 1;
    for (const char* side : {"W", "E"}) {
        cmd.input = std::format("SIDE {} CONSTANT PAR 1.5 10. 270. 15.\n", side);
        EXPECT_EQ(compare(std::string("oned-") + side, cmd), "");
    }
    // Turned, so that its ends differ in y, in a direction that picks its
    // end over its start.
    cmd.grid.alpha = 0.3F;
    cmd.preset = [](model::Modules& m) { m.swcomm3.dnorth = 35.F; };
    cmd.input = "SIDE NW CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("oned-turned", cmd), "");
    cmd.grid = Grid();
    cmd.preset = [](model::Modules& m) { m.swcomm2.optg = 3; };
    cmd.input = "SIDE N CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("curvilinear", cmd), "");
}

TEST(Swboun, Segments) {
    Command cmd;
    cmd.min_points = 13;
    cmd.input = "SEGMENT IJ 0 5 7 5 7 0 CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("ij", cmd), "");
    cmd.min_points = 0;
    cmd.input = "STAT SEG GRID I=0 J=0 I=3 J=0 I=3 J=0 I=9 J=1 CON PAR 1.2 8. 90. 12.\n";
    EXPECT_EQ(compare("off-grid", cmd), "");
    cmd.input = "SEGMENT IJ 4 0 CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("one-point", cmd), "");
    cmd.input = "SEGMENT IJ 0 0 3 2 5 5 CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("diagonal", cmd), "");
    cmd.grid.dry = {{3, 1}, {4, 1}};
    cmd.input = "SEGMENT IJ 0 0 7 0 CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("dry-points", cmd), "");
    cmd.grid = Grid();
    cmd.grid.myc = 1;
    cmd.grid.oned = true;
    cmd.min_points = 8;
    cmd.input = "SEGMENT IJ 0 0 7 0 CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("oned", cmd), "");
}

// The point at radius r on ray iy of the annular sector below, or between
// rays.
std::pair<float, float> on_ray(double r, double iy) {
    const double t = 0.3 + (0.43 * (iy - 1.));
    return {static_cast<float>(r * std::cos(t)), static_cast<float>(r * std::sin(t))};
}

// An annular sector that turns through 270 degrees: 8 rings 300 m apart from
// a radius of 500 m, and 12 rays 0.43 radians apart, so that CVMESH's first
// attempt, from the first grid point, fails for points far round.
std::pair<float, float> sector(int ix, int iy) {
    return on_ray(500. + (300. * (ix - 1)), iy);
}

// (x, y) as a command gives it.
std::string xy(std::pair<float, float> p) {
    return std::format("{:.4f} {:.4f} ", p.first, p.second);
}

// After a point that CVMESH puts outside the grid or in a cell with a dry
// corner, SWAN reads KGRPNT outside the grid for the next point but the
// first, so the cases give such points last.
TEST(Swboun, SegmentsInXY) {
    Command cmd;
    cmd.min_points = 13;
    cmd.input = "SEGMENT XY 0. 500. 700. 500. 700. 0. CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("grid-points", cmd), "");
    // Between grid points, one just outside the grid but on its outline, and
    // an inner point, which is no boundary point.
    cmd.min_points = 9;
    cmd.input = "SEG LOC 0. 140. -0.4 360. 0. 500. 260. 500.4 300. 300. CON PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("between", cmd), "");
    // Outside the grid, too far from its outline.
    cmd.min_points = 6;
    cmd.input = "SEGMENT XY 700. 0. 700. 500. 702. 250. CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("outside", cmd), "");
    cmd.input = "SEGMENT XY 700. 0. 700. 500. -2000. 9000. CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("far-outside", cmd), "");
    cmd.preset = [](model::Modules& m) { m.swcomm4.intes = 20; };
    EXPECT_EQ(compare("far-outside-test-output", cmd), "");
    cmd.min_points = 9;
    cmd.input = "SEG XY 0. 140. -0.4 360. 0. 500. 260. 500.4 300. 300. CON PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("between-test-output", cmd), "");
    cmd.preset = [](model::Modules& m) { m.ocpcomm4.itest = 150; };
    EXPECT_EQ(compare("between-itest", cmd), "");

    // A turned grid with dry points: a point in a cell whose lower left
    // corner is dry is not active.
    cmd.grid.alpha = 0.3F;
    cmd.grid.dry = {{1, 1}, {2, 1}, {8, 6}};
    cmd.preset = [](model::Modules& m) {
        m.swcomm3.dnorth = 90.F;
        m.swcomm2.cvleft = true;
    };
    const auto turned = [](float u, float v) {
        const float cosa = std::cos(0.3F);
        const float sina = std::sin(0.3F);
        return std::pair{(u * cosa) - (v * sina), (u * sina) + (v * cosa)};
    };
    cmd.min_points = 5;
    cmd.input = "SEGMENT XY " + xy(turned(700.F, 0.F)) + xy(turned(700.F, 400.F)) +
                xy(turned(50.F, 50.F)) + "CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("dry-corner", cmd), "");

    // With offsets, which READXY takes off the coordinates.
    cmd.grid = Grid();
    cmd.min_points = 13;
    cmd.preset = [](model::Modules& m) {
        m.swcomm2.xoffs = 1000.F;
        m.swcomm2.yoffs = 2000.F;
        m.ocpcomm4.itest = 150;
    };
    cmd.input = "SEGMENT XY 1000. 2500. 1700. 2500. 1700. 2000. CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("offsets", cmd), "");

    // A curvilinear grid: the outer ring, from its first grid point to a
    // point inside the grid near its last, which CVMESH's second attempt
    // finds; the last ray, to a point on it, which CVMESH finds on the
    // outline; and the inner ring.
    cmd.grid.mxc = 8;
    cmd.grid.myc = 12;
    cmd.grid.at = sector;
    cmd.preset = [](model::Modules& m) { m.swcomm2.optg = 3; };
    cmd.min_points = 30;
    cmd.input = "SEGMENT XY " + xy(sector(8, 1)) + xy(on_ray(2500., 11.8)) + xy(on_ray(550., 12)) +
                xy(sector(1, 1)) + "CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("curvilinear", cmd), "");
    cmd.preset = [](model::Modules& m) {
        m.swcomm2.optg = 3;
        m.ocpcomm4.itest = 120;
    };
    EXPECT_EQ(compare("curvilinear-itest", cmd), "");
    // On a chord between grid points of the outer ring, and on the arc
    // beyond it, which is outside the grid.
    const auto [x3, y3] = sector(8, 3);
    const auto [x4, y4] = sector(8, 4);
    cmd.preset = [](model::Modules& m) {
        m.swcomm2.optg = 3;
        m.swcomm4.intes = 20;
    };
    cmd.min_points = 3;
    cmd.input = "SEGMENT XY " + xy(sector(8, 1)) + xy({(x3 + x4) / 2.F, (y3 + y4) / 2.F}) +
                xy(on_ray(2600., 3.5)) + "CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("curvilinear-chord-and-arc", cmd), "");

    // A 1-D grid, and a point beyond its end.
    cmd.grid = Grid();
    cmd.grid.myc = 1;
    cmd.grid.oned = true;
    cmd.preset = [](model::Modules& m) { m.swcomm4.intes = 20; };
    cmd.min_points = 8;
    cmd.input = "SEGMENT XY 0. 0. 350. 30. 700. 0. 750. 0. CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("oned", cmd), "");
}

TEST(Swboun, Parameters) {
    Command cmd;
    cmd.input = "SIDE W CONSTANT PAR 1.5 10. 270.\n";
    EXPECT_EQ(compare("default-power", cmd), "");
    cmd.preset = [](model::Modules& m) { m.swcomm3.dshape = 1; };
    EXPECT_EQ(compare("default-degrees", cmd), "");
    for (const char* dd : {"400.", "-5.", "-999."}) {
        cmd.preset = [](model::Modules& m) {
            m.swcomm3.dshape = 1;
            m.swcomm1.ovexcv(16) = -999.F;
        };
        cmd.input = std::format("SIDE W CONSTANT PAR 1.5 10. 270. {}\n", dd);
        EXPECT_EQ(compare(std::string("degrees") + dd, cmd), "");
    }
    cmd.preset = [](model::Modules& m) { m.swcomm3.ddir = 0.1745329F; };
    for (const char* dd : {"0.", "-2.", "80.", "800."}) {
        cmd.input = std::format("SIDE W UNIFORM PAR HS=1.5 PER=10. DIR=270. DD={}\n", dd);
        EXPECT_EQ(compare(std::string("power") + dd, cmd), "");
    }
    cmd.preset = [](model::Modules& m) {
        m.swcomm3.ddir = 0.1745329F;
        m.swcomm3.lspnar = true;
    };
    cmd.input = "SIDE W PAR PAR 1.5 10. 270. 800.\n";
    EXPECT_EQ(compare("narrow-reported", cmd), "");
    cmd.preset = [](model::Modules& m) { m.ocpcomm4.itest = 80; };
    cmd.input = "SIDE W CONSTANT PAR 1.5 10. 270. 15.\n";
    EXPECT_EQ(compare("test-output", cmd), "");
}

TEST(Swboun, Files) {
    Command cmd;
    cmd.files["bnd.sp2"] = spectral_file({{0., 250.}, {0., 500.}});
    cmd.input = "SIDE W CONSTANT FILE 'bnd.sp2' 2\n";
    EXPECT_EQ(compare("constant", cmd), "");
    cmd.input = "SIDE W CON SPEC 'bnd.sp2'\n";
    EXPECT_EQ(compare("spec-default-seq", cmd), "");
    cmd.files.clear();
    EXPECT_EQ(compare("missing", cmd), "");
    cmd.files["a.sp2"] = spectral_file({{0., 0.}});
    cmd.files["b.sp2"] = spectral_file({{0., 500.}, {0., 400.}});
    cmd.input = "SIDE W VARIABLE FILE 0. 'a.sp2' 1 250. 'b.sp2' 2 400. ' ' 3\n";
    EXPECT_EQ(compare("variable", cmd), "");
}

TEST(Swboun, Variable) {
    Command cmd;
    // Lengths between grid points, 100 m apart.
    cmd.input = "SIDE W VARIABLE PAR 0. 1.5 10. 270. 15. 260. 2. 9. 260. 14. 500. 1. 8. 250. 13.\n";
    EXPECT_EQ(compare("par", cmd), "");
    cmd.input = "SEGMENT IJ 0 0 0 5 VAR PAR 100. 1.5 10. 270. 15. 300. 2. 9. 260. 14.\n";
    EXPECT_EQ(compare("par-segment", cmd), "");
    cmd.input =
        "SEGMENT IJ 0 0 0 2 VAR PAR 0. 1.5 10. 270. 15. 900. 2. 9. 260. 14. 1200. 1. 8. "
        "250. 13.\n";
    EXPECT_EQ(compare("short-segment", cmd), "");
    cmd.files["a.sp2"] = spectral_file({{0., 0.}});
    cmd.input = "SIDE W VAR FILE 0. 'a.sp2' 1 300. ' ' 4\n";
    EXPECT_EQ(compare("seq-too-large", cmd), "");
}

TEST(Swboun, Nest) {
    Command cmd;
    const std::vector<std::pair<double, double>> outline = {
        {0., 0.},     {350., 0.},   {700., 0.}, {700., 250.},
        {700., 500.}, {350., 500.}, {0., 500.}, {0., 250.}};
    cmd.files["nest.sp2"] = spectral_file(outline);
    cmd.min_points = 20;
    cmd.input = "NEST 'nest.sp2' CLOSED\n";
    EXPECT_EQ(compare("closed", cmd), "");
    cmd.input = "NEST 'nest.sp2' OPEN\n";
    EXPECT_EQ(compare("open", cmd), "");
    cmd.input = "NEST 'nest.sp2'\n";
    EXPECT_EQ(compare("default", cmd), "");
    cmd.files["nest.sp2"] = spectral_file(outline, true);
    cmd.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    EXPECT_EQ(compare("nonstationary", cmd), "");
}

// An unformatted sequential record as gfortran writes it, its length before
// and after its bytes.
std::string record(const std::string& bytes) {
    const auto length = static_cast<std::uint32_t>(bytes.size());
    std::string marker(sizeof length, '\0');
    std::memcpy(marker.data(), &length, sizeof length);
    return marker + bytes + marker;
}

// The bytes of REAL or INTEGER values.
template <typename T>
std::string bytes(const std::vector<T>& values) {
    std::string out(values.size() * sizeof(T), '\0');
    std::memcpy(out.data(), values.data(), out.size());
    return out;
}

// A location's mean parameters and spectrum, NFRE by NANG values.
std::vector<float> spectrum(int nfre, int nang, int k) {
    std::vector<float> values(static_cast<std::size_t>(nfre) * static_cast<std::size_t>(nang));
    int i = 0;
    for (float& value : values) {
        value = 0.001F * static_cast<float>(((i * 7) + k) % 23);
        ++i;
    }
    return values;
}

enum class Wam : std::uint8_t { kFree, kCray, kWk };

// A WAM nesting file with a spectrum at each location (lon, lat): its
// heading of 12 directions and 6 frequencies, then each location's mean
// parameters, date and spectrum, list-directed or in unformatted records,
// the date REAL (CRAY) or of lwdate characters (WK).
std::string wam_file(Wam format, const std::vector<std::pair<float, float>>& points,
                     int lwdate = 12) {
    constexpr int nang = 12;
    constexpr int nfre = 6;
    const std::vector<float> heading = {static_cast<float>(nang),
                                        static_cast<float>(nfre),
                                        0.2618F,
                                        0.0418F,
                                        1.1F,
                                        static_cast<float>(points.size()),
                                        0.F};
    std::string out;
    if (format == Wam::kFree) {
        for (const float v : heading) {
            out += std::format(" {:.9g}", v);
        }
        out += "\n";
    } else {
        out += record(bytes(heading));
    }
    int k = 0;
    for (const auto& [lon, lat] : points) {
        const std::vector<float> values = spectrum(nfre, nang, k);
        const float emean = 0.5F + (0.1F * static_cast<float>(k));
        if (format == Wam::kFree) {
            out += std::format("{:.9g} {:.9g} 20240101.000000 {:.9g} 1.25 0.08\n", lon, lat, emean);
            std::size_t i = 0;
            for (int ifre = 0; ifre < nfre; ++ifre) {
                for (int iang = 0; iang < nang; ++iang) {
                    out += std::format(" {:.9g}", values[i++]);
                }
                out += "\n";
            }
        } else if (format == Wam::kCray) {
            out += record(bytes(std::vector<float>{lon, lat, 20240101.F, emean, 1.25F, 0.08F}));
            out += record(bytes(values));
        } else {
            const std::string date =
                std::string("20240101000000").substr(0, static_cast<std::size_t>(lwdate));
            out += record(bytes(std::vector<float>{lon, lat}) + date +
                          bytes(std::vector<float>{emean, 1.25F, 0.08F}));
            out += record(bytes(values));
        }
        ++k;
    }
    return out;
}

// The outline of the default grid, 700 by 500 m, as WAM's locations around
// it: longitudes and latitudes from (3, 50) on a sphere of LENDEG metres a
// degree.
std::vector<std::pair<float, float>> wam_outline() {
    const double lendeg = 2.E7 / 180.;
    const double coslat = std::cos(50. * std::numbers::pi / 180.);
    std::vector<std::pair<float, float>> points;
    for (const auto& [x, y] : std::vector<std::pair<double, double>>{{0., 0.},
                                                                     {350., 0.},
                                                                     {700., 0.},
                                                                     {700., 250.},
                                                                     {700., 500.},
                                                                     {350., 500.},
                                                                     {0., 500.},
                                                                     {0., 250.}}) {
        points.emplace_back(static_cast<float>(3. + (x / (lendeg * coslat))),
                            static_cast<float>(50. + (y / lendeg)));
    }
    return points;
}

// The default grid from (x0, y0), its meshes step apart.
Grid grid_at(float x0, float y0, float step) {
    Grid g;
    g.x0 = x0;
    g.y0 = y0;
    g.dx = step;
    g.dy = step;
    return g;
}

// Test points on the grid's boundary, as SWBOUN's caller gives them.
void boundary_test_points(model::Modules& m) {
    m.swcomm4.nptst = 2;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    model::MGenarr& g = m.m_genarr;
    g.xytst.allocate({4});
    g.xytst(1) = 2;
    g.xytst(2) = 1;
    g.xytst(3) = m.swcomm3.mxc;
    g.xytst(4) = 3;
}

// No case gives BCWAMN a single location, after which SWAN loops for ever.
TEST(Swboun, WamNest) {
    Command cmd;
    cmd.files["wam.lst"] = "wam.dat\n";
    cmd.min_points = 20;
    cmd.files["wam.dat"] = wam_file(Wam::kFree, wam_outline());
    cmd.input = "WAMNEST 'wam.lst' FREE\n";
    EXPECT_EQ(compare("free", cmd), "");
    cmd.input = "WAMNEST 'wam.lst' FREE 3. 50. 14\n";
    EXPECT_EQ(compare("free-origin", cmd), "");
    cmd.files["wam.dat"] = wam_file(Wam::kCray, wam_outline());
    cmd.input = "WAMNEST 'wam.lst' UNFORMATTED CRAY\n";
    EXPECT_EQ(compare("cray", cmd), "");
    cmd.files["wam.dat"] = wam_file(Wam::kWk, wam_outline());
    cmd.input = "WAMNEST 'wam.lst' UNFORMATTED WKSTAT\n";
    EXPECT_EQ(compare("wk", cmd), "");
    cmd.files["wam.dat"] = wam_file(Wam::kWk, wam_outline(), 10);
    cmd.input = "WAMNEST 'wam.lst' UNFORMATTED WKSTAT 3. 50. 10\n";
    EXPECT_EQ(compare("wk-short-date", cmd), "");
    // An unknown keyword leaves BTYPE undefined: the file is read as WK's.
    cmd.files["wam.dat"] = wam_file(Wam::kWk, wam_outline());
    cmd.input = "WAMNEST 'wam.lst' BINARY\n";
    EXPECT_EQ(compare("unknown-format", cmd), "");

    // Dry points on the boundary, and test output with test points on it.
    cmd.files["wam.dat"] = wam_file(Wam::kFree, wam_outline());
    cmd.input = "WAMNEST 'wam.lst' FREE\n";
    cmd.grid.dry = {{2, 1}, {3, 1}, {8, 4}};
    cmd.min_points = 15;
    EXPECT_EQ(compare("dry", cmd), "");
    cmd.grid.dry = {};
    cmd.preset = [](model::Modules& m) {
        m.ocpcomm4.itest = 80;
        boundary_test_points(m);
    };
    EXPECT_EQ(compare("test-output", cmd), "");

    // Two files in a row.
    cmd.preset = [](model::Modules&) {};
    cmd.files["wam2.lst"] = "wam2.dat\n";
    cmd.files["wam2.dat"] = wam_file(Wam::kCray, wam_outline());
    cmd.calls = 2;
    cmd.input = "WAMNEST 'wam.lst' FREE 3. 50. 12 WAMNEST 'wam2.lst' UNFORMATTED CRAY 3. 50.\n";
    EXPECT_EQ(compare("two-files", cmd), "");
    cmd.calls = 1;

    // Spherical coordinates: a grid in degrees, its points on the locations.
    cmd.grid = grid_at(3.F, 50.F, 0.05F);
    cmd.preset = [](model::Modules& m) { m.swcomm4.kspher = 1; };
    std::vector<std::pair<float, float>> degrees;
    for (const auto& [i, j] : std::vector<std::pair<int, int>>{
             {0, 0}, {35, 0}, {70, 0}, {70, 25}, {70, 50}, {35, 50}, {0, 50}, {0, 25}}) {
        degrees.emplace_back(3.F + (0.005F * static_cast<float>(i)),
                             50.F + (0.005F * static_cast<float>(j)));
    }
    cmd.files["wam.dat"] = wam_file(Wam::kFree, degrees);
    EXPECT_EQ(compare("spherical", cmd), "");

    // A grid turned off the locations' axes: no boundary points.
    cmd.grid = {};
    cmd.grid.alpha = 0.3F;
    cmd.preset = [](model::Modules&) {};
    cmd.files["wam.dat"] = wam_file(Wam::kFree, wam_outline());
    cmd.min_points = 0;
    EXPECT_EQ(compare("turned", cmd), "");
}

// A WAVEWATCH III spectral file with a spectrum at each location (lon,
// lat), of 10 frequencies and 9 directions: formatted as ww3_outp writes
// it, or unformatted.
std::string ww3_file(bool formatted, const std::vector<std::pair<float, float>>& points,
                     const std::string& title = "WAVEWATCH III SPECTRA") {
    constexpr int nfre = 10;
    constexpr int nang = 9;
    std::vector<float> frequencies(nfre);
    for (int i = 0; float& f : frequencies) {
        f = static_cast<float>(0.04 * std::pow(1.1, i++));
    }
    // Nautical directions in radians, from 1 down, round the circle.
    std::vector<float> directions(nang);
    for (int i = 0; float& d : directions) {
        d = static_cast<float>(
            std::fmod(1. - (i++ * 2. * std::numbers::pi / nang) + (2. * std::numbers::pi),
                      2. * std::numbers::pi));
    }
    const auto npoints = static_cast<int>(points.size());
    std::string out;
    if (formatted) {
        out += std::format("'{:<21}' {:6d}{:6d}{:6d} '{:<30}'\n", title, nfre, nang, npoints,
                           "spectral resolution for points");
        const auto lines = [&](const std::vector<float>& values, int per_line, int width) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                out += std::format("{:{}.4f}", values[i], width);
                if ((i + 1) % static_cast<std::size_t>(per_line) == 0 || i + 1 == values.size()) {
                    out += "\n";
                }
            }
        };
        lines(frequencies, 8, 10);
        lines(directions, 7, 11);
        out += "20240101 000000\n";
        int k = 0;
        for (const auto& [lon, lat] : points) {
            out += std::format("'{:<10}'{:7.2f}{:7.2f}{:10.1f}{:7.2f}{:6.1f}{:7.2f}{:6.1f}\n",
                               std::format("P{}", k), lat, lon, 25., 5., 270., 0., 0.);
            lines(spectrum(nfre, nang, k), 7, 11);
            ++k;
        }
        return out;
    }
    std::string first = std::format("{:<21}", title);
    first += bytes(std::vector<int>{nfre, nang, npoints});
    first += std::format("{:<30}", "spectral resolution for points");
    out += record(first);
    out += record(bytes(frequencies));
    out += record(bytes(directions));
    out += record(bytes(std::vector<int>{20240101, 0}));
    int k = 0;
    for (const auto& [lon, lat] : points) {
        out += record(std::format("{:<10}", std::format("P{}", k)) +
                      bytes(std::vector<float>{lat, lon, 25.F, 5.F, 270.F, 0.F, 0.F}));
        out += record(bytes(spectrum(nfre, nang, k)));
        ++k;
    }
    return out;
}

TEST(Swboun, Ww3Nest) {
    // The outline of a 7 by 5 km grid, nearly: from (3, 50) in hundredths of
    // a degree, the precision of the formatted file.
    const std::vector<std::pair<float, float>> outline = {
        {3.F, 50.F},    {3.05F, 50.F},   {3.1F, 50.F},  {3.1F, 50.02F},
        {3.1F, 50.05F}, {3.05F, 50.05F}, {3.F, 50.05F}, {3.F, 50.02F}};
    Command cmd;
    cmd.grid = grid_at(0.F, 0.F, 1000.F);
    cmd.min_points = 15;
    cmd.files["ww3.spc"] = ww3_file(true, outline);
    cmd.input = "WW3 'ww3.spc' FREE CLOSED 3. 50.\n";
    EXPECT_EQ(compare("free-closed", cmd), "");
    cmd.input = "WWIII 'ww3.spc' FREE 3. 50.\n";
    EXPECT_EQ(compare("free-default", cmd), "");
    cmd.files["ww3.spc"] = ww3_file(false, outline);
    cmd.input = "WW3 'ww3.spc' UNFORMATTED OPEN 3. 50.\n";
    EXPECT_EQ(compare("unformatted-open", cmd), "");
    cmd.preset = [](model::Modules& m) {
        m.ocpcomm4.itest = 80;
        boundary_test_points(m);
    };
    EXPECT_EQ(compare("test-output", cmd), "");
    cmd.preset = [](model::Modules&) {};

    // Spherical coordinates: a grid in degrees, its points on the locations.
    cmd.grid = grid_at(3.F, 50.F, 0.01F);
    cmd.preset = [](model::Modules& m) { m.swcomm4.kspher = 1; };
    cmd.files["ww3.spc"] = ww3_file(true, {{3.F, 50.F},
                                           {3.03F, 50.F},
                                           {3.07F, 50.F},
                                           {3.07F, 50.03F},
                                           {3.07F, 50.05F},
                                           {3.03F, 50.05F},
                                           {3.F, 50.05F},
                                           {3.F, 50.03F}});
    cmd.input = "WW3 'ww3.spc' FREE CLOSED\n";
    EXPECT_EQ(compare("spherical", cmd), "");

    // Errors: a missing origin, which leaves the locations off the grid, a
    // file that is not WAVEWATCH III's, one location, and missing and
    // unknown keywords.
    cmd.grid = grid_at(0.F, 0.F, 1000.F);
    cmd.preset = [](model::Modules&) {};
    cmd.min_points = 0;
    cmd.files["ww3.spc"] = ww3_file(true, outline);
    cmd.input = "WW3 'ww3.spc' FREE CLOSED\n";
    EXPECT_EQ(compare("no-origin", cmd), "");
    cmd.files["ww3.spc"] = ww3_file(true, outline, "WAVEWATCH II SPECTRA");
    cmd.input = "WW3 'ww3.spc' FREE CLOSED 3. 50.\n";
    EXPECT_EQ(compare("not-ww3", cmd), "");
    cmd.files["ww3.spc"] = ww3_file(false, {{3.F, 50.F}});
    cmd.input = "WW3 'ww3.spc' UNFORMATTED 3. 50.\n";
    EXPECT_EQ(compare("one-location", cmd), "");
    cmd.input = "WW3 'ww3.spc'\n";
    EXPECT_EQ(compare("no-format", cmd), "");
    cmd.files["ww3.spc"] = ww3_file(true, outline);
    cmd.input = "WW3 'ww3.spc' FREE SIDEWAYS 3. 50.\n";
    EXPECT_EQ(compare("unknown-closure", cmd), "");
}

TEST(Swboun, Errors) {
    Command cmd;
    cmd.input = "SIDE W CONSTANT PAR 1.5 10. 270. 15.\n";
    cmd.preset = [](model::Modules& m) { m.swcomm3.mcgrd = 1; };
    EXPECT_EQ(compare("no-bottom", cmd), "");
    cmd.input = "NEST 'nest.sp2' CLOSED\n";
    EXPECT_EQ(compare("nest-no-bottom", cmd), "");
    cmd.input = "WAMNEST 'wam.dat' FREE\n";
    EXPECT_EQ(compare("wam-no-bottom", cmd), "");
    cmd.input = "WW3 'ww3.dat' CLOSED\n";
    EXPECT_EQ(compare("ww3-no-bottom", cmd), "");
    cmd.preset = [](model::Modules&) {};
    cmd.input = "SIDE W FOO\n";
    EXPECT_EQ(compare("wrong-values", cmd), "");
}

TEST(Swboun, Commands) {
    Command cmd;
    cmd.files["bnd.sp2"] = spectral_file({{0., 250.}});
    cmd.calls = 4;
    cmd.input =
        "SHAPE PM PEAK DSPR DEGREES SIDE W CONSTANT PAR 1.5 10. 270. 15. "
        "SEGMENT IJ 7 0 7 5 CONSTANT FILE 'bnd.sp2' 1 SHAPE JONSWAP\n";
    EXPECT_EQ(compare("four", cmd), "");
    cmd.preset = [](model::Modules& m) { m.ocpcomm4.itest = 50; };
    EXPECT_EQ(compare("four-test-output", cmd), "");
}

TEST(Swboun, Corpus) {
    // The CGRID of each case: its origin, angle, extent and meshes.
    struct Case {
        const char* name;
        Grid grid;
        bool oned;
    };
    const Case cases[] = {
        {"outer", {21, 13, 5000.F, 8000.F, 250.F, 250.F, -1.754465F, {}, false, {}}, false},
        {"transect", {81, 1, 0.F, 0.F, 10.F, 0.F, 0.F, {}, true, {}}, true}};
    for (const Case& k : cases) {
        const std::string input = differential::corpus_file(std::string(k.name) + "/INPUT");
        std::istringstream lines(input);
        Command cmd;
        cmd.calls = 0;
        cmd.grid = k.grid;
        const bool oned = k.oned;
        cmd.preset = [oned](model::Modules& m) {
            m.swcomm3.oned = oned;
            m.swcomm3.dnorth = 90.F;
        };
        for (std::string line; std::getline(lines, line);) {
            if (line.starts_with("BOUNDSPEC ")) {
                cmd.input += line.substr(10) + " ";
                ++cmd.calls;
                const std::size_t quote = line.find('\'');
                const std::string file =
                    line.substr(quote + 1, line.find('\'', quote + 1) - quote - 1);
                cmd.files[file] = differential::corpus_file(std::string(k.name) + "/" + file);
            }
        }
        cmd.input += "\n";
        cmd.min_points = k.oned ? 1 : 20;
        EXPECT_EQ(compare(k.name, cmd), "") << cmd.input;
    }
    // inner: BOUNDNEST1 NEST 'inner.nst' CLOSED.
    const std::string input = differential::corpus_file("inner/INPUT");
    const std::size_t at = input.find("BOUNDNEST1 ");
    ASSERT_NE(at, std::string::npos);
    Command cmd;
    cmd.grid = {31, 25, 4971.87F, 6479.57F, 50.F, 50.F, -1.754465F, {}, false, {}};
    cmd.preset = [](model::Modules& m) { m.swcomm3.dnorth = 90.F; };
    cmd.input = input.substr(at + 11, input.find('\n', at) - at - 10);
    cmd.files["inner.nst"] = differential::inner_nest();
    cmd.min_points = 100;
    EXPECT_EQ(compare("inner", cmd), "") << cmd.input;
}

// Unstructured grids of 6 by 4 squares of 100 m, their side x = 0 marked 1
// and the rest of their boundary 2. SwanBpntlist lists the outer polygon from
// the corner at the origin on along the boundary face it meets first, which
// the random diagonal of the first square decides: counterclockwise along the
// side y = 0 here, ...
const meshes::Spec kCounterclockwise{.nx = 6, .ny = 4, .seed = 1};
// ... and clockwise up the side x = 0 here.
const meshes::Spec kClockwise{.nx = 6, .ny = 4, .seed = 3};
// An island of 2 by 2 squares, whose polygon SwanBpntlist lists clockwise,
// with the grid on its left.
const meshes::Spec kIsland{.nx = 6, .ny = 4, .seed = 5, .holes = {{2, 4, 1, 3}}};

// The vertex of the grid nearest its grid point (i, j), numbered from 1.
int vertex(const meshes::Mesh& mesh, const meshes::Spec& s, int i, int j) {
    const float x = s.spacing * static_cast<float>(i);
    const float y = s.spacing * static_cast<float>(j);
    std::size_t nearest = 0;
    float least = std::numeric_limits<float>::infinity();
    for (std::size_t k = 0; k < mesh.xy.size(); ++k) {
        const float dx = mesh.xy[k][0] - x;
        const float dy = mesh.xy[k][1] - y;
        if ((dx * dx) + (dy * dy) < least) {
            least = (dx * dx) + (dy * dy);
            nearest = k;
        }
    }
    return static_cast<int>(nearest) + 1;
}

// A point of a SEGMENT XY.
std::string point(float x, float y) {
    return std::format("{:.4f} {:.4f}", x, y);
}

// The vertex nearest grid point (i, j), as a point of a SEGMENT XY.
std::string vertex_xy(const meshes::Mesh& mesh, const meshes::Spec& s, int i, int j) {
    const std::array<float, 2>& xy = mesh.xy[static_cast<std::size_t>(vertex(mesh, s, i, j) - 1)];
    return point(xy[0], xy[1]);
}

// A SEGMENT XY through the points, one a line, with constant values.
std::string segment_xy(const std::vector<std::string>& points) {
    std::string input = "SEGMENT XY &\n";
    for (const std::string& p : points) {
        input += " " + p + " &\n";
    }
    return input + " CONSTANT PAR 1.5 10. 270. 15.\n";
}

// A SEGMENT IJ through the vertices, with constant values.
std::string segment_ij(const std::vector<int>& vertices) {
    std::string input = "SEGMENT IJ";
    for (const int k : vertices) {
        input += " " + std::to_string(k);
    }
    return input + " CONSTANT PAR 1.5 10. 270. 15.\n";
}

TEST(Swboun, MeshSegments) {
    // Parts of the outer polygon: there and back along the side y = 0, and
    // from one side to the next round the corner at the origin, either way
    // and from either side. On each grid they run along BLIST each of the
    // four ways: in its order or against it, past its first vertex or not.
    struct Chain {
        std::string name;
        std::vector<std::array<int, 2>> points;
    };
    const std::vector<Chain> chains = {
        {"there-and-back", {{0, 0}, {6, 0}, {0, 0}}},
        {"left-to-bottom", {{0, 2}, {3, 0}}},
        {"corner-to-left", {{6, 0}, {0, 1}}},
        {"bottom-to-left", {{2, 0}, {0, 3}}},
        {"left-to-top", {{0, 1}, {2, 4}}},
    };
    for (const meshes::Spec& s : {kCounterclockwise, kClockwise}) {
        const meshes::Mesh mesh = meshes::mesh(s);
        Command cmd;
        cmd.mesh = mesh;
        cmd.min_points = 3;
        const std::string seed = std::to_string(s.seed);
        for (const Chain& chain : chains) {
            std::vector<std::string> points;
            points.reserve(chain.points.size());
            for (const auto& [i, j] : chain.points) {
                points.push_back(vertex_xy(mesh, s, i, j));
            }
            cmd.input = segment_xy(points);
            EXPECT_EQ(compare(chain.name + "-" + seed, cmd), "") << cmd.input;
        }
        // By vertex index: from the origin to the far corner and on.
        cmd.input =
            segment_ij({vertex(mesh, s, 0, 0), vertex(mesh, s, 6, 4), vertex(mesh, s, 0, 4)});
        EXPECT_EQ(compare("ij-" + seed, cmd), "") << cmd.input;
    }
}

TEST(Swboun, MeshMessages) {
    const meshes::Spec& s = kCounterclockwise;
    const meshes::Mesh mesh = meshes::mesh(s);
    Command cmd;
    cmd.mesh = mesh;
    cmd.min_points = 3;
    // An interior vertex, last, by its coordinates and by its index: the walk
    // to it runs along the polygon of the point before, to the boundary vertex
    // nearest it in number.
    cmd.input =
        segment_xy({vertex_xy(mesh, s, 0, 0), vertex_xy(mesh, s, 6, 0), vertex_xy(mesh, s, 3, 2)});
    EXPECT_EQ(compare("interior-xy", cmd), "") << cmd.input;
    cmd.input = segment_ij({vertex(mesh, s, 0, 0), vertex(mesh, s, 6, 0), vertex(mesh, s, 3, 2)});
    EXPECT_EQ(compare("interior-k", cmd), "") << cmd.input;
    // A point outside the grid, or the index 0, makes SWAN read XCUGRDGL and
    // YCUGRDGL outside the array (vertex -1 or 0) for DET: not tested.
}

TEST(Swboun, MeshIsland) {
    const meshes::Spec& s = kIsland;
    const meshes::Mesh mesh = meshes::mesh(s);
    Command cmd;
    cmd.mesh = mesh;
    cmd.min_points = 3;
    // Along the island's side y = 100 and back, then across the island to
    // its far corner.
    cmd.input = segment_xy({vertex_xy(mesh, s, 2, 1), vertex_xy(mesh, s, 4, 1),
                            vertex_xy(mesh, s, 2, 1), vertex_xy(mesh, s, 4, 3)});
    EXPECT_EQ(compare("along", cmd), "") << cmd.input;
    // A point in the island's hole just beside that side, which SwanFindPoint
    // takes for the side's nearer end: a walk from a vertex to itself, with
    // DET 0, all round the island.
    cmd.input = segment_xy({vertex_xy(mesh, s, 2, 1), point(220.F, 100.5F)});
    EXPECT_EQ(compare("beside", cmd), "") << cmd.input;
}

TEST(Swboun, MeshSides) {
    const std::vector<std::pair<std::string, std::string>> sides = {{"1-ccw", "1 CCW"},
                                                                    {"1-clockwise", "1 CLOCKWISE"},
                                                                    {"2", "2"},
                                                                    {"2-clockwise", "2 CLOCKW"}};
    for (const meshes::Spec& s : {kCounterclockwise, kClockwise, kIsland}) {
        Command cmd;
        cmd.mesh = meshes::mesh(s);
        cmd.min_points = 5;
        for (const auto& [name, side] : sides) {
            cmd.input = std::format("SIDE {} CONSTANT PAR 1.5 10. 270. 15.\n", side);
            EXPECT_EQ(compare(name + "-" + std::to_string(s.seed), cmd), "") << cmd.input;
        }
    }
    Command cmd;
    cmd.mesh = meshes::mesh(kCounterclockwise);
    // A marker that no vertex has is not tested: SWAN then allocates no point,
    // and its IF (ASSOCIATED(TMP)) DEALLOCATE(TMP) (swanpre2.f:3872) frees a
    // pointer it never set.
    // Values that vary along the side, at lengths between its vertices.
    cmd.min_points = 15;
    cmd.input =
        "SIDE 2 VARIABLE PAR 0. 1.5 10. 270. 15. 650. 2. 9. 260. 14. 1600. 1. 8. 250. 13.\n";
    EXPECT_EQ(compare("variable", cmd), "");
}

TEST(Swboun, MeshTestOutput) {
    Command cmd;
    cmd.mesh = meshes::mesh(kIsland);
    cmd.min_points = 5;
    cmd.input = "SIDE 1 CONSTANT PAR 1.5 10. 270. 15.\n";
    cmd.preset = [](model::Modules& m) { m.ocpcomm4.itest = 50; };
    EXPECT_EQ(compare("blist", cmd), "");
    // BLIST larger than the polygons need, which SwanBpntlist keeps: the
    // outer polygon's column ends in zeros, the vertex 0 that the test output
    // passes over.
    cmd.preset = [](model::Modules& m) {
        m.ocpcomm4.itest = 50;
        m.swancompdata.blist.allocate({30, 3});
    };
    EXPECT_EQ(compare("blist-padded", cmd), "");
}

TEST(Swboun, MeshCommands) {
    // The side x = 0, then a segment along the side y = 400 into it, from a
    // second call, which lists the polygons no more.
    const meshes::Spec& s = kCounterclockwise;
    const meshes::Mesh mesh = meshes::mesh(s);
    Command cmd;
    cmd.mesh = mesh;
    cmd.calls = 2;
    cmd.min_points = 10;
    cmd.input = "SIDE 1 CLOCKWISE CONSTANT PAR 1.5 10. 270. 15. " +
                segment_xy({vertex_xy(mesh, s, 6, 4), vertex_xy(mesh, s, 0, 2)});
    EXPECT_EQ(compare("two", cmd), "") << cmd.input;
}

TEST(Swboun, MeshParallel) {
    // The parallel branches as the serial build compiles them, where no
    // SWREDUCE is reached: global vertex numbers counted backwards, EXCMARK 2,
    // which leaves the boundary marked 2 out of BVERTG, and polygon markers
    // BMARK with 1 and 2 swapped, which the test output lists for every
    // polygon.
    Command cmd;
    cmd.mesh = meshes::mesh(kIsland);
    cmd.min_points = 5;
    cmd.preset = [](model::Modules& m) {
        model::SwanGriddata& g = m.swangriddata;
        model::SwanCompdata& cd = m.swancompdata;
        m.m_parall.parll = true;
        m.ocpcomm4.itest = 50;
        g.excmark = 2;
        g.ivertg.allocate({g.nverts});
        for (int i = 1; i <= g.nverts; ++i) {
            g.ivertg(i) = g.nverts + 1 - i;
        }
        cd.bmark.allocate({cd.blist.ubound(0), cd.blist.ubound(1)});
        for (int j = 1; j <= cd.blist.ubound(1); ++j) {
            for (int ip = 1; ip <= cd.blist.ubound(0); ++ip) {
                const int v = cd.blist(ip, j);
                cd.bmark(ip, j) = v > 0 ? 3 - g.vmark(v) : 0;
            }
        }
    };
    for (const auto& [name, side] : std::vector<std::pair<std::string, std::string>>{
             {"marker-1", "1"}, {"marker-2", "2 CLOCKWISE"}}) {
        cmd.input = std::format("SIDE {} CONSTANT PAR 1.5 10. 270. 15.\n", side);
        EXPECT_EQ(compare(name, cmd), "") << cmd.input;
    }
}

}  // namespace
}  // namespace barracuda::swan
