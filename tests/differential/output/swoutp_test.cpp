// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOUTP against the reference: output requests of every kind, a table on
// PRINTF with its heading and one in its own file, a block on PRINTF and one
// as data, 2-D and 1-D spectra, a table of an empty set and a request of no
// kind, at points on a regular grid with land and dry points, off it and on
// a curve, a frame and the computational grid itself; with the test output
// of ITEST and AC2TST, the trace, or the screen on PRINTF; with currents,
// variable wind and the wave-driven force; due and not yet due in a
// nonstationary run; after a severe error, without requests; the spectra
// of the surfbeat model; blocks and tables of a node in a parallel run; and
// the end of the run at a request for a point set that does not exist.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "compda_fields.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "output/swoutp.hpp"
#include "quantity_names.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void swoutp_(const float* ac2, const float* spcsig, const float* spcdir,
                        const float* compda, const int* xytst, const int* kgrpnt,
                        const float* xcgrid, const float* ycgrid, double* ourqt);

namespace barracuda::swan {
namespace {

struct Point {
    float x;
    float y;
};

// Grid points (ix, iy) on land and dry ones.
constexpr std::array<std::array<int, 2>, 3> kLand{{{5, 2}, {3, 5}, {7, 6}}};
constexpr std::array<std::array<int, 2>, 2> kDry{{{4, 4}, {6, 1}}};

// A model with a regular grid of mxc by myc points and its point sets, the
// arguments of SWOUTP, and the output requests that tests add.
struct Case {
    model::Modules m{};
    testing::SpectralGrid g;
    std::vector<float> ac2;
    std::vector<float> compda;
    std::vector<int> kgrpnt;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    // The test points of AC2TST: (2, 3) and (5, 4).
    std::array<int, 4> xytst{2, 3, 5, 4};
    std::vector<double> ourqt = std::vector<double>(model::OutpData::max_outp_req, -9999.);
    // What OURQT should start with after SWOUTP, when not empty.
    std::vector<double> expected_ourqt;

    Case(int mxc, int myc);

    // The user coordinates of computational grid coordinates (xc, yc),
    // counted from 0.
    [[nodiscard]] Point user(float xc, float yc) const {
        const auto& c3 = m.swcomm3;
        return {c3.xpc + (c3.cospc * xc * c3.dx) - (c3.sinpc * yc * c3.dy),
                c3.ypc + (c3.sinpc * xc * c3.dx) + (c3.cospc * yc * c3.dy)};
    }

    void add_points(std::string_view type, std::string_view name,
                    const std::vector<Point>& grid_points) {
        model::Opsdat n{};
        n.pstype = type;
        n.psname = name;
        const int mip = static_cast<int>(grid_points.size());
        n.mip = mip;
        n.xp.allocate({mip});
        n.yp.allocate({mip});
        for (int ip = 1; ip <= mip; ++ip) {
            const Point p = user(grid_points[ip - 1].x, grid_points[ip - 1].y);
            n.xp(ip) = p.x;
            n.yp(ip) = p.y;
        }
        m.outp_data.fops.push_back(std::move(n));
    }

    void add_frame(std::string_view name, int mx, int my, std::array<float, 5> opr) {
        model::Opsdat n{};
        n.pstype = "F";
        n.psname = name;
        n.opi(1) = mx;
        n.opi(2) = my;
        for (int k = 1; k <= 5; ++k) {
            n.opr(k) = opr[static_cast<std::size_t>(k - 1)];
        }
        n.mip = mx * my;
        n.xp.allocate({0});
        n.yp.allocate({0});
        m.outp_data.fops.push_back(std::move(n));
    }

    // Request irq, next in list FORQ, of quantities ivtyp of point set
    // psname on unit nref, with the factors fac of a block and the output
    // times oqr.
    void request(std::string_view rqtype, std::string_view psname, int nref,
                 const std::vector<int>& ivtyp, const std::vector<float>& fac = {},
                 std::array<double, 2> oqr = {-1., -1.}) {
        auto& od = m.outp_data;
        if (od.nreoq == 0) {
            od.forq.clear();
        }
        od.nreoq = od.nreoq + 1;
        model::Orqdat r{};
        r.rqtype = rqtype;
        r.psname = psname;
        const int nvar = static_cast<int>(ivtyp.size());
        r.oqi(1) = nref;
        r.oqi(2) = od.nreoq;
        r.oqi(3) = nvar;
        r.oqi(4) = 1;
        r.oqr(1) = oqr[0];
        r.oqr(2) = oqr[1];
        r.ivtyp.allocate({nvar});
        for (int ivar = 1; ivar <= nvar; ++ivar) {
            r.ivtyp(ivar) = ivtyp[static_cast<std::size_t>(ivar - 1)];
        }
        const int nfac = static_cast<int>(fac.size());
        r.fac.allocate({nfac});
        for (int k = 1; k <= nfac; ++k) {
            r.fac(k) = fac[static_cast<std::size_t>(k - 1)];
        }
        od.outp_files(od.nreoq) = "swoutp" + std::to_string(od.nreoq) + ".out";
        od.forq.push_back(std::move(r));
    }
};

Case::Case(int mxc, int myc) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    testing::set_quantity_names(m);
    auto& c1 = m.swcomm1;
    auto& c3 = m.swcomm3;
    auto& c4 = m.ocpcomm4;
    c4.prtest = 32;
    c4.printf = 33;
    c4.screen = 34;
    c4.maxerr = 4;
    c4.itmopt = 1;
    m.ocpcomm2.projid = "BARRA";
    m.ocpcomm2.projnr = "T7";
    m.ocpcomm2.projt1 = "Output requests";
    m.ocpcomm2.projt2 = "of SWAN";
    m.ocpcomm2.projt3 = "in a test";
    m.ocpcomm2.inst = "Delft University of Technology";
    m.ocpcomm2.vertxt = "41.51";
    c1.chtime = "19990421.064500";

    // SWINIT's output parameters and spectral tail
    c1.outpar(1) = 0.F;
    c1.outpar(2) = 1.F;
    c1.outpar(3) = 1.F;
    c1.outpar(4) = 0.F;
    c1.outpar(5) = 0.1F;
    for (int k = 36; k <= 50; ++k) {
        c1.outpar(k) = 1000.F;
    }
    c1.outpar(51) = 5.F;
    c3.pwtail(1) = 4.F;
    c3.pwtail(2) = 2.5F;
    c3.pwtail(3) = 5.F;
    c3.pwtail(4) = 3.F;
    c3.depmin = 0.05F;
    c3.grav = 9.81F;
    c3.rho = 1025.F;
    c3.degrad = testing::kPi / 180.F;
    c3.dnorth = 90.F;
    c3.u10 = 8.F;
    c3.wdip = 1.2F;
    m.swcomm4.lendeg = 1.11E5F;
    m.m_parall.iammaster = true;
    m.m_parall.inode = 1;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    m.timecomm.tinic = 0.;
    m.timecomm.dt = 600.;
    m.timecomm.tfinc = 3000.;
    m.timecomm.timco = 3000.;

    // The regular grid
    m.swcomm2.optg = 1;
    c3.mxc = mxc;
    c3.myc = myc;
    c3.dx = 100.F;
    c3.dy = 100.F;
    c3.alpc = 0.3F;
    c3.xpc = 1000.F;
    c3.ypc = 2000.F;
    c3.cospc = std::cos(c3.alpc);
    c3.sinpc = std::sin(c3.alpc);
    c3.xclen = static_cast<float>(mxc - 1) * c3.dx;
    c3.yclen = static_cast<float>(myc - 1) * c3.dy;
    c3.xcp = -(c3.xpc * c3.cospc) - (c3.ypc * c3.sinpc);
    c3.ycp = (c3.xpc * c3.sinpc) - (c3.ypc * c3.cospc);
    c3.mcgrd = (mxc * myc) + 1;
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    // Point 1 is SWAN's dummy point.
    kgrpnt.resize(mcgrd - 1);
    xcgrid.resize(mcgrd - 1);
    ycgrid.resize(mcgrd - 1);
    const auto grid_index = [mxc](int ix, int iy) {
        return static_cast<std::size_t>(ix - 1) +
               (static_cast<std::size_t>(iy - 1) * static_cast<std::size_t>(mxc));
    };
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const std::size_t k = grid_index(ix, iy);
            kgrpnt[k] = static_cast<int>(k) + 2;
            const Point p = user(static_cast<float>(ix - 1), static_cast<float>(iy - 1));
            xcgrid[k] = p.x;
            ycgrid[k] = p.y;
        }
    }
    for (const auto& [ix, iy] : kLand) {
        if (ix <= mxc && iy <= myc) {
            kgrpnt[grid_index(ix, iy)] = 1;
        }
    }

    g = testing::spectral_grid(m, 12, 10, 0.05F, 0.5F, 0.F);
    const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
    ac2.assign(nspec * mcgrd, 0.F);
    for (std::size_t ip = 1; ip < mcgrd; ++ip) {
        const auto spectrum = testing::jonswap(g, 0.5F + (3.F * unit(rng)),
                                               4.F + (10.F * unit(rng)), 6.3F * unit(rng), rng);
        std::copy(spectrum.begin(), spectrum.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(ip * nspec));
    }

    // Every field SWOEXD reads in its own COMPDA column, and the wave
    // height that SWOEXF reads.
    int column = 2;
    for (const testing::CompdaField j : testing::kCompdaFields) {
        c3.*j = column++;
    }
    for (const testing::CompdaField j : testing::kOptionalCompdaFields) {
        c3.*j = column++;
    }
    c3.jhs = column;
    c3.mcmvar = column;
    compda.resize(mcgrd * static_cast<std::size_t>(c3.mcmvar));
    for (float& value : compda) {
        value = 0.1F + (5.F * unit(rng));
    }
    const auto at = [&](int j, std::size_t ip) -> float& {
        return compda[(static_cast<std::size_t>(j - 1) * mcgrd) + ip];
    };
    for (std::size_t ip = 0; ip < mcgrd; ++ip) {
        at(c3.jdp2, ip) = ip == 0 ? 0.F : 0.5F + (60.F * unit(rng));
        at(c3.jhs, ip) = ip == 0 ? 0.F : 0.1F + (2.9F * unit(rng));
        at(c3.jvx2, ip) = (2.F * unit(rng)) - 1.F;
        at(c3.jvy2, ip) = (2.F * unit(rng)) - 1.F;
        at(c3.jwx2, ip) = (20.F * unit(rng)) - 10.F;
        at(c3.jwy2, ip) = (20.F * unit(rng)) - 10.F;
    }
    for (const auto& [ix, iy] : kDry) {
        if (ix <= mxc && iy <= myc) {
            at(c3.jdp2, grid_index(ix, iy) + 1) = 0.02F;
        }
    }

    // The point sets: points in the grid, near land and dry points, and
    // off it; a curve, the computational grid, a frame partly off it, and
    // a set without points.
    m.outp_data.fops.clear();
    add_points("P", "BUOYS",
               {{0.35F, 0.42F},
                {2.6F, 1.3F},
                {5.5F, 4.7F},
                {3.2F, 2.8F},
                {6.8F, 2.5F},
                {-0.6F, 3.3F},
                {4.4F, 0.15F}});
    std::vector<Point> curve;
    curve.reserve(5);
    for (int k = 0; k < 5; ++k) {
        curve.push_back({0.5F + (1.25F * static_cast<float>(k)), 0.5F + static_cast<float>(k)});
    }
    add_points("C", "TRANSECT", curve);
    add_frame("COMPGRID", mxc, myc, {c3.xpc, c3.ypc, c3.xclen, c3.yclen, c3.alpc});
    add_frame("FRAME", 4, 3, {1100.F, 2100.F, 400.F, 300.F, 0.5F});
    add_points("P", "EMPTY", {});
}

// Runs SWOUTP on both sides, from case c, and returns what they wrote and how
// they differ.
testing::Written run(Case& c, const std::string& name) {
    std::vector<double> ourqt_ref = c.ourqt;
    model::Modules after{};
    return testing::compare_writers(
        name,
        [&] {
            differential::store(c.m);
            swoutp_(c.ac2.data(), c.g.spcsig.data(), c.g.spcdir.data(), c.compda.data(),
                    c.xytst.data(), c.kgrpnt.data(), c.xcgrid.data(), c.ycgrid.data(),
                    ourqt_ref.data());
            differential::load(after);
        },
        [&](fortran::Io& io) {
            swoutp(c.m, io, c.ac2.data(), c.g.spcsig.data(), c.g.spcdir.data(), c.compda.data(),
                   c.xytst.data(), c.kgrpnt.data(), c.xcgrid.data(), c.ycgrid.data(),
                   c.ourqt.data());
        },
        [&] {
            std::string text = testing::joined(differential::differences(c.m, after));
            text += differential::mismatches<double>(c.ourqt, ourqt_ref);
            if (!c.expected_ourqt.empty() &&
                !std::equal(c.expected_ourqt.begin(), c.expected_ourqt.end(), c.ourqt.begin())) {
                text += "OURQT is not as expected\n";
            }
            return text;
        });
}

// The names of the files a case wrote, and those of units.
std::vector<std::string> names(const testing::Written& written) {
    std::vector<std::string> files;
    files.reserve(written.files.size());
    for (const auto& entry : written.files) {
        files.push_back(entry.first);
    }
    return files;
}

std::vector<std::string> fort(std::initializer_list<int> units) {
    std::vector<std::string> files;
    for (const int unit : units) {
        files.push_back("fort." + std::to_string(unit));
    }
    return files;
}

void request_every_kind(Case& c) {
    c.request("TABP", "BUOYS", 33, {1, 2, 4, 10, 11, 13, 26});
    c.request("TABS", "TRANSECT", 35, {3, 10, 12, 7});
    c.request("BLKP", "COMPGRID", 33, {4, 10}, {1.F, 0.F});
    c.request("BLKD", "FRAME", 36, {10, 26, 13}, {0.F, 1.F, 2.F});
    c.request("SPEC", "BUOYS", 37, {});
    c.request("SPE1", "TRANSECT", 38, {});
    c.request("TABS", "EMPTY", 39, {10});
    c.request("XXXX", "BUOYS", 33, {10});
}

TEST(Swoutp, EveryKindOfRequest) {
    {
        Case c(7, 6);
        request_every_kind(c);
        const auto written = run(c, "plain");
        EXPECT_EQ(written.differences, "");
        EXPECT_EQ(names(written), fort({33, 34, 35, 36, 37, 38}));
    }
    {
        Case c(7, 6);
        request_every_kind(c);
        c.m.ocpcomm4.itest = 100;
        c.m.swcomm4.nptst = 2;
        c.m.swcomm4.testfl = true;
        const auto written = run(c, "test_output");
        EXPECT_EQ(written.differences, "");
        EXPECT_EQ(names(written), fort({32, 33, 34, 35, 36, 37, 38}));
    }
    {
        Case c(7, 6);
        request_every_kind(c);
        c.m.ocpcomm4.ltrace = true;
        c.m.ocpcomm4.itrace = 100000;
        c.m.ocpcomm4.itest = 10;
        c.m.swcomm4.nptst = 2;
        const auto written = run(c, "trace");
        EXPECT_EQ(written.differences, "");
        EXPECT_EQ(names(written), fort({32, 33, 34, 35, 36, 37, 38}));
    }
    {
        Case c(7, 6);
        request_every_kind(c);
        c.m.ocpcomm4.screen = 33;
        const auto written = run(c, "screen_is_printf");
        EXPECT_EQ(written.differences, "");
        EXPECT_EQ(names(written), fort({33, 35, 36, 37, 38}));
    }
}

TEST(Swoutp, CurrentsAndForce) {
    Case c(7, 6);
    c.m.swcomm3.icur = 1;
    c.m.swcomm2.varwi = true;
    c.m.ocpcomm4.itest = 80;
    c.request("TABP", "BUOYS", 33, {10, 19, 20, 17, 5, 26});
    c.request("SPEC", "BUOYS", 37, {});
    const auto written = run(c, "currents");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({32, 33, 34, 37}));
}

TEST(Swoutp, Nonstationary) {
    Case c(7, 6);
    c.m.swcomm3.nstatm = 1;
    c.request("TABP", "BUOYS", 33, {10, 13}, {}, {1800., 1200.});
    c.request("TABP", "TRANSECT", 36, {10}, {}, {5000., 600.});
    c.request("SPEC", "BUOYS", 37, {}, {}, {-1., -1.});
    c.request("TABS", "TRANSECT", 35, {10, 11}, {}, {0., 600.});
    const auto written = run(c, "nonstationary");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({33, 34, 35, 37}));
}

TEST(Swoutp, StopsAfterSevereErrors) {
    Case c(7, 6);
    request_every_kind(c);
    c.m.ocpcomm4.leverr = 4;
    const auto written = run(c, "severe");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({34}));
}

TEST(Swoutp, NoRequests) {
    Case c(7, 6);
    c.m.ocpcomm4.itest = 100;
    c.m.swcomm4.nptst = 2;
    c.m.swcomm4.testfl = true;
    const auto written = run(c, "none");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({33}));
}

TEST(Swoutp, Surfbeat) {
    Case c(7, 6);
    c.m.swcomm3.lsrfb = true;
    auto& iem = c.m.swaniem;
    iem.ntf = 8;
    iem.dfiem = 0.01F;
    iem.ebig.allocate({c.m.swcomm3.mdc, iem.ntf, c.m.swcomm3.mcgrd});
    std::mt19937 rng(4152);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> energy(0.001F, 0.5F);
    for (int indx = 1; indx <= c.m.swcomm3.mcgrd; ++indx) {
        for (int is = 1; is <= iem.ntf; ++is) {
            for (int id = 1; id <= c.m.swcomm3.mdc; ++id) {
                iem.ebig(id, is, indx) = energy(rng);
            }
        }
    }
    c.request("SPBC", "BUOYS", 37, {});
    c.request("SPL1", "TRANSECT", 38, {});
    c.request("SPEC", "BUOYS", 39, {});
    const auto written = run(c, "surfbeat");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({34, 37, 38, 39}));
}

// Blocks in a parallel run go to SWBLKP, which writes those of this node's
// points; the halo leaves none on a grid this small.
TEST(Swoutp, ParallelBlocks) {
    Case c(5, 6);
    c.m.m_parall.parll = true;
    c.request("BLKP", "COMPGRID", 36, {4, 10}, {1.F, 0.F});
    c.request("BLKD", "FRAME", 35, {10, 13}, {0.F, 0.F});
    const auto written = run(c, "parallel_blocks");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({34}));
}

// Tables and spectra of the points of node 2, at the lower left of the
// grid, in a nonstationary run, with the times of the requests in OURQT.
TEST(Swoutp, ParallelTables) {
    Case c(7, 6);
    auto& par = c.m.m_parall;
    par.parll = true;
    par.lmxf = true;
    par.lmyf = true;
    par.inode = 2;
    par.iammaster = false;
    c.m.swcomm3.nstatm = 1;
    c.request("TABS", "BUOYS", 35, {10, 4}, {}, {1200., 600.});
    c.request("SPEC", "BUOYS", 37, {}, {}, {-1., -1.});
    c.expected_ourqt = {1200., -1.};
    const auto written = run(c, "parallel_tables");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({35, 37}));
}

// A NetCDF table (TABC) of node 2's points in a parallel run, which SWAN
// built with -netcdf passes to the master through SWBLKP's block file.
TEST(Swoutp, ParallelNetcdfTable) {
    Case c(7, 6);
    auto& par = c.m.m_parall;
    par.parll = true;
    par.lmxf = true;
    par.lmyf = true;
    par.inode = 2;
    par.iammaster = false;
    c.request("TABC", "BUOYS", 35, {10, 4, 26});
    c.m.outp_data.outp_files(1) = "table.nc";
    const auto written = run(c, "parallel_netcdf_table");
    EXPECT_EQ(written.differences, "");
    EXPECT_EQ(names(written), fort({35}));
}

// SWAN ends the run with a runtime error when a request names a point set
// that does not exist. The files the port leaves are not compared: its
// output buffers are lost when it stops.
TEST(Swoutp, MissingPointSet) {
    namespace fs = std::filesystem;
    Case c(7, 6);
    c.request("TABS", "BUOYS", 35, {10});
    c.request("TABP", "NOWHERE", 33, {10});
    const fs::path start = fs::current_path();
    const fs::path root = start / "writers_test" / "Swoutp.MissingPointSet";
    fs::create_directories(root / "gfortran");
    fs::create_directories(root / "port");
    std::vector<double> ourqt_ref = c.ourqt;
    const differential::io::Exit reference = differential::io::run_child([&] {
        fs::current_path(root / "gfortran");
        differential::store(c.m);
        swoutp_(c.ac2.data(), c.g.spcsig.data(), c.g.spcdir.data(), c.compda.data(), c.xytst.data(),
                c.kgrpnt.data(), c.xcgrid.data(), c.ycgrid.data(), ourqt_ref.data());
    });
    const differential::io::Exit port = differential::io::run_child([&] {
        fs::current_path(root / "port");
        fortran::Io io;
        swoutp(c.m, io, c.ac2.data(), c.g.spcsig.data(), c.g.spcdir.data(), c.compda.data(),
               c.xytst.data(), c.kgrpnt.data(), c.xcgrid.data(), c.ycgrid.data(), c.ourqt.data());
    });
    // writers_test/ stays: tests in other processes may be using it.
    fs::remove_all(root);

    EXPECT_EQ(reference.status, 2);
    EXPECT_EQ(port.status, 2);
    const std::string line = reference.err.substr(0, reference.err.find('\n'));
    EXPECT_TRUE(line.starts_with("At line 515 of file ") && line.ends_with("swanout1.f"))
        << reference.err;
    EXPECT_EQ(port.err.substr(0, port.err.find('\n')), "At line 515 of file swanout1.f");
    EXPECT_EQ(differential::io::runtime_error_message(port.err),
              differential::io::runtime_error_message(reference.err));
}

}  // namespace
}  // namespace barracuda::swan
