// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BCFILE against the reference, reading the heading of a boundary file as
// SWBOUN asks for it, with a new node it then appends to FBNDFIL:
// - TPAR files, in stationary mode too;
// - SWAN spectral files, stationary and not, with comment lines, Cartesian
//   and spherical locations, absolute and relative frequencies, nautical and
//   Cartesian directions in either order, 2-D spectra and 1-D ones with
//   their spreading, energy and variance densities, the blocks a file may
//   leave out, and every message on an odd heading;
// - nesting files, whose locations make the boundary points of the grid
//   through SWBCPT, closed and open, and ones that miss the grid;
// - several files in a row, a missing file, and the test output.
//
// SWAN leaves IOPTT, and so BFILED(6), undefined for a stationary file; the
// comparison takes the port's zero for it, and the test output, which prints
// it, comes with nonstationary files only. No case gives a file of another
// kind, for which SWAN leaves nearly everything undefined, nor test output
// for a file without quantities, whose count SWAN prints undefined.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "boundary/bcfile.hpp"
#include "command/ocpmix.hpp"
#include "fortran/io.hpp"
#include "grid/cgboun.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void bcfile_append(const char* bctype, const float* xcgrid, const float* ycgrid,
                              const int* kgrpnt, const int* xytst, const int* kgrbnd, int* donall);

namespace barracuda::swan {
namespace {

constexpr int kTestUnit = 34;
// The computational grid: kMx by kMy points kStep apart from the origin.
constexpr int kMx = 8;
constexpr int kMy = 6;
constexpr float kStep = 100.F;

struct Heading {
    std::string first = "SWAN   1";
    std::vector<std::string> comments = {"$   Data produced by SWAN version 41.51",
                                         "!   Project: BCU;  run number: OUTR"};
    bool time = false;
    int ioptt = 1;
    std::string locations = "LOCATIONS";
    std::vector<std::pair<double, double>> points = {{0., 0.}, {350., 0.}, {700., 0.}};
    std::string frequencies = "AFREQ";
    int nfre = 10;
    std::string directions = "NDIR";
    // The first direction and the step to the next, in degrees.
    double first_direction = 0.;
    double direction_step = 10.;
    int nang = 36;
    // NQUANT, or none for a heading without quantities.
    int nquant = 1;
    bool quant = true;
    // Per quantity: its name, unit and exception value.
    std::vector<std::vector<std::string>> quantities = {{"VaDens", "m2/Hz/degr", "-0.9900E+02"}};
};

std::string labelled(const std::string& item, const std::string& comment) {
    std::string text = item;
    text.resize(40, ' ');
    return text + comment + "\n";
}

// The heading as SPECOUT writes it, and the first spectrum's line.
std::string text(const Heading& h) {
    std::string out = labelled(h.first, "Swan standard spectral file, version");
    for (const std::string& comment : h.comments) {
        out += comment + "\n";
    }
    if (h.time) {
        out += labelled("TIME", "time-dependent data");
        out += labelled(std::format("{:6d}", h.ioptt), "time coding option");
    }
    if (!h.locations.empty()) {
        out += labelled(h.locations, "locations in x-y-space");
        out += labelled(std::format("{:6d}", h.points.size()), "number of locations");
        for (const auto& [x, y] : h.points) {
            out += std::format("{:15.4f}{:15.4f}\n", x, y);
        }
    }
    if (!h.frequencies.empty()) {
        out += labelled(h.frequencies, "absolute frequencies in Hz");
        out += labelled(std::format("{:6d}", h.nfre), "number of frequencies");
        for (int ifre = 0; ifre < h.nfre; ++ifre) {
            out += std::format("{:10.6f}\n", 0.035 * std::pow(1.1, ifre));
        }
    }
    if (!h.directions.empty()) {
        out += labelled(h.directions, "spectral nautical directions in degr");
        out += labelled(std::format("{:6d}", h.nang), "number of directions");
        for (int iang = 0; iang < h.nang; ++iang) {
            out += std::format("{:10.4f}\n", h.first_direction + (h.direction_step * iang));
        }
    }
    if (h.quant) {
        out += "QUANT\n";
        out += labelled(std::format("{:6d}", h.nquant), "number of quantities in table");
        for (const std::vector<std::string>& q : h.quantities) {
            out += labelled(q[0], "quantity");
            out += labelled(q[1], "unit");
            out += labelled(q[2], "exception value");
        }
    }
    if (h.time) {
        out += labelled("20000101.000000", "date and time");
    }
    return out + "FACTOR\n    0.12345678E-03\n";
}

// The heading of a 1-D file: no directions, and three quantities.
Heading one_dimensional() {
    Heading h;
    h.directions = "";
    h.nquant = 3;
    h.quantities = {{"VaDens", "m2/Hz", "-0.9900E+02"},
                    {"NDIR", "degr", "-0.9990E+03"},
                    {"DSPRDEGR", "degr", "-0.9000E+01"}};
    return h;
}

struct Read {
    std::vector<std::string> files;
    std::map<std::string, std::string> data;
    std::string bctype = "PNTS";
    bool donall = false;
    std::function<void(model::Modules&)> preset = [](model::Modules&) {};
};

// A regular grid, all wet, and its outline as CGBOUN finds it.
void grid(model::Modules& m) {
    model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& g = m.m_genarr;
    c3.mxc = kMx;
    c3.myc = kMy;
    c3.mcgrd = (kMx * kMy) + 1;
    g.kgrpnt.allocate({kMx, kMy});
    g.xcgrid.allocate({kMx, kMy});
    g.ycgrid.allocate({kMx, kMy});
    for (int iy = 1; iy <= kMy; ++iy) {
        for (int ix = 1; ix <= kMx; ++ix) {
            g.kgrpnt(ix, iy) = ((iy - 1) * kMx) + ix + 1;
            g.xcgrid(ix, iy) = static_cast<float>(ix - 1) * kStep;
            g.ycgrid(ix, iy) = static_cast<float>(iy - 1) * kStep;
        }
    }
    g.kgrbnd.allocate({(4 * kMx * kMy) + 8}, -99);
    g.xytst.allocate({2}, 0);
    fortran::Io io;
    cgboun(m, io, g.kgrpnt.data(), g.kgrbnd.data());
}

std::string compare(const std::string& label, const Read& r) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<int> donall_port;
    std::vector<int> donall_ref;

    differential::sides::Case c;
    c.files = r.data;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm4.prtest = kTestUnit;
        m.swcomm2.lxoffs = true;
        grid(m);
        r.preset(m);
    };
    c.reference = [&] {
        differential::store(m);
        const model::MGenarr& g = m.m_genarr;
        for (const std::string& file : r.files) {
            model::Modules state;
            differential::load(state);
            state.ocpcomm2.filenm = file;
            differential::store(state);
            int donall = r.donall ? 1 : 0;
            bcfile_append(r.bctype.data(), g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(),
                          g.xytst.data(), g.kgrbnd.data(), &donall);
            donall_ref.push_back(donall);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        const model::MGenarr& g = m.m_genarr;
        for (const std::string& file : r.files) {
            port_after.ocpcomm2.filenm = file;
            bool donall = r.donall;
            model::Bspcdat node;
            bcfile(port_after, io, port_after.ocpcomm2.filenm.view(), r.bctype, node,
                   g.xcgrid.data(), g.ycgrid.data(), g.kgrpnt.data(), g.xytst.data(),
                   g.kgrbnd.data(), donall);
            donall_port.push_back(donall ? 1 : 0);
            if (stpnow(port_after, io)) {
                break;
            }
            model::MBndspec& b = port_after.m_bndspec;
            if (!b.lbfils) {
                b.fbndfil.assign(1, node);
                b.lbfils = true;
            } else {
                b.fbndfil.push_back(node);
            }
        }
    };
    c.differences = [&] {
        // BFILED(6) of a stationary file.
        auto& ref_files = ref_after.m_bndspec.fbndfil;
        const auto& port_files = port_after.m_bndspec.fbndfil;
        for (std::size_t i = 0; i < ref_files.size() && i < port_files.size(); ++i) {
            if (ref_files[i].bfiled(1) == 0) {
                ref_files[i].bfiled(6) = port_files[i].bfiled(6);
            }
        }
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        if (donall_port != donall_ref) {
            report += "DONALL differs\n";
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

Read one(const Heading& h, const std::string& bctype = "PNTS") {
    Read r;
    r.files = {"bnd.sp2"};
    r.data["bnd.sp2"] = text(h);
    r.bctype = bctype;
    return r;
}

TEST(Bcfile, Tpar) {
    Read r;
    r.files = {"bnd.tpar"};
    r.data["bnd.tpar"] = "TPAR\n20000101.000000 1.5 10. 270. 15.\n";
    r.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    EXPECT_EQ(compare("nonstationary", r), "");
    r.preset = [](model::Modules&) {};
    EXPECT_EQ(compare("stationary-mode", r), "");
}

TEST(Bcfile, Spectral) {
    Heading h;
    EXPECT_EQ(compare("stationary", one(h)), "");
    h.time = true;
    h.ioptt = 3;
    Read r = one(h);
    r.preset = [](model::Modules& m) { m.swcomm3.nstatm = 1; };
    EXPECT_EQ(compare("nonstationary", r), "");
    r.preset = [](model::Modules&) {};
    EXPECT_EQ(compare("nonstationary-in-stationary-mode", r), "");
    h = Heading();
    h.frequencies = "RFREQ";
    h.directions = "CDIR";
    h.quantities = {{"EnDens", "J/m2/Hz/degr", "-99"}};
    h.comments = {};
    EXPECT_EQ(compare("cartesian-energy", one(h)), "");
    h.first_direction = 355.;
    h.direction_step = -10.;
    EXPECT_EQ(compare("decreasing", one(h)), "");
    h = Heading();
    h.locations = "LONLAT";
    h.points = {{-1.5, 51.2}, {0.25, 51.4}};
    Read lonlat = one(h);
    lonlat.preset = [](model::Modules& m) { m.swcomm4.kspher = 1; };
    EXPECT_EQ(compare("lonlat", lonlat), "");
    EXPECT_EQ(compare("one-dimensional", one(one_dimensional())), "");
    h = one_dimensional();
    h.quantities[1] = {"CDIR", "degr", "-999"};
    h.quantities[2] = {"POWER", "-", "-9"};
    EXPECT_EQ(compare("one-dimensional-power", one(h)), "");
    h.quantities[2] = {"DSPRPOWER", "degr", "-9"};
    EXPECT_EQ(compare("power-in-degrees", one(h)), "");
    h.quantities[2] = {"DEGR", "degr", "-9"};
    EXPECT_EQ(compare("degrees", one(h)), "");
    // Nautical directions that 180+DNORTH-DIRDEG rounds otherwise than
    // 180+(DNORTH-DIRDEG), and an exception value that NINT rounds.
    h = Heading();
    h.first_direction = 0.1234;
    h.direction_step = 10.0371;
    h.quantities = {{"VaDens", "m2/Hz/degr", "-99.7"}};
    Read nautical = one(h);
    nautical.preset = [](model::Modules& m) { m.swcomm3.dnorth = 85.37F; };
    EXPECT_EQ(compare("nautical-rounding", nautical), "");
}

TEST(Bcfile, OddHeadings) {
    Heading h;
    h.locations = "";
    EXPECT_EQ(compare("no-locations", one(h)), "");
    h.frequencies = "";
    EXPECT_EQ(compare("no-frequencies", one(h)), "");
    h = Heading();
    h.directions = "";
    h.nquant = 1;
    EXPECT_EQ(compare("no-directions", one(h)), "");
    h = Heading();
    h.quant = false;
    EXPECT_EQ(compare("no-quantities", one(h)), "");
    h = Heading();
    h.nquant = 3;
    h.quantities = one_dimensional().quantities;
    EXPECT_EQ(compare("incompatible", one(h)), "");
    h = one_dimensional();
    h.quantities = {{"AcDens", "m2s/Hz", "0"}, {"XDIR", "degr", "-9"}, {"WIDTH", "degr", "-9"}};
    EXPECT_EQ(compare("incorrect-quantities", one(h)), "");
    h = Heading();
    h.first_direction = 0.;
    h.direction_step = 10.;
    h.nang = 5;
    Read r = one(h);
    // 0, 10, 20, 15, 40: the fourth is out of order.
    r.data["bnd.sp2"] = text(h);
    const std::string twenty = "   20.0000\n   30.0000\n";
    r.data["bnd.sp2"].replace(r.data["bnd.sp2"].find(twenty), twenty.size(),
                              "   20.0000\n   15.0000\n");
    EXPECT_EQ(compare("out-of-order", r), "");
    h.first_direction = 40.;
    h.direction_step = -10.;
    r = one(h);
    const std::string twenty_down = "   20.0000\n   10.0000\n";
    r.data["bnd.sp2"].replace(r.data["bnd.sp2"].find(twenty_down), twenty_down.size(),
                              "   20.0000\n   25.0000\n");
    EXPECT_EQ(compare("out-of-order-decreasing", r), "");
}

// The nesting boundary along the grid's outline, counterclockwise from the
// origin.
std::vector<std::pair<double, double>> outline() {
    const double xmax = (kMx - 1) * static_cast<double>(kStep);
    const double ymax = (kMy - 1) * static_cast<double>(kStep);
    return {{0., 0.},     {xmax / 2., 0.},   {xmax, 0.}, {xmax, ymax / 2.},
            {xmax, ymax}, {xmax / 2., ymax}, {0., ymax}, {0., ymax / 2.}};
}

TEST(Bcfile, Nest) {
    Heading h;
    h.points = outline();
    EXPECT_EQ(compare("closed", one(h, "NEST")), "");
    Read open = one(h, "NEST");
    open.donall = true;
    EXPECT_EQ(compare("open", open), "");
    h.points = {{-500., -500.}, {-400., -500.}};
    EXPECT_EQ(compare("off-the-grid", one(h, "NEST")), "");
    h = Heading();
    h.points = outline();
    h.locations = "LONLAT";
    EXPECT_EQ(compare("spherical-locations", one(h, "NEST")), "");
    h.locations = "LOCATIONS";
    Read spherical = one(h, "NEST");
    spherical.preset = [](model::Modules& m) { m.swcomm4.kspher = 1; };
    EXPECT_EQ(compare("cartesian-locations", spherical), "");
    h = Heading();
    h.locations = "";
    h.frequencies = "";
    EXPECT_EQ(compare("not-a-nesting-file", one(h, "NEST")), "");
}

TEST(Bcfile, Files) {
    Read r;
    const Heading first;
    Heading second = one_dimensional();
    second.points = {{100., 200.}};
    // A file named again would be open already, and read on from where the
    // heading ended.
    r.files = {"a.sp2", "b.sp1", "c.sp2"};
    r.data["a.sp2"] = text(first);
    r.data["b.sp1"] = text(second);
    r.data["c.sp2"] = text(first);
    r.preset = [](model::Modules& m) { m.swcomm2.nbspec = 5; };
    EXPECT_EQ(compare("three", r), "");
    r.files = {"a.sp2", "missing.sp2"};
    EXPECT_EQ(compare("missing", r), "");
    Heading h;
    h.time = true;
    Read test = one(h);
    test.preset = [](model::Modules& m) {
        m.swcomm3.nstatm = 1;
        m.ocpcomm4.itest = 80;
    };
    EXPECT_EQ(compare("test-output", test), "");
    // Nonstationary, as SWAN prints BFILED(6) undefined for a stationary
    // file.
    h.points = outline();
    test = one(h, "NEST");
    test.preset = [](model::Modules& m) {
        m.swcomm3.nstatm = 1;
        m.ocpcomm4.itest = 80;
    };
    EXPECT_EQ(compare("test-output-nest", test), "");
}

}  // namespace
}  // namespace barracuda::swan
