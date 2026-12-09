// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RETSTP against the reference, as SWREAD calls it once KEYWIS has taken
// TEST's POINTS: test points as grid indices (IJ, also by default, after
// an unknown keyword and before the bottom) on a regular grid and as vertex
// numbers on an unstructured one, active, inactive and off the grid or the
// part of it a node computes; no points; the 51st point, which ends the
// list; a point set already in FOPS; the files of PAR, S1D and S2D, with
// their default names, in stationary and nonstationary runs, Cartesian and
// spherical coordinates, with and without Sswell and a current, and in
// parallel runs; runs that have to stop once a file is open; points in
// coordinates (XY) on the regular grid, inside it, outside it and its box,
// and at an inactive point; and with trace output. XY points on an
// unstructured grid wait for SwanFindPoint.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/nwline.hpp"
#include "command/retstp.hpp"
#include "session.hpp"

extern "C" void retstp_(int* lxytst, int* xytst, int* kgrpnt, int* kgrbnd, float* xcgrid,
                        float* ycgrid, float* spcsig, float* spcdir);

extern "C" void nwline_();

extern "C" void inkeyw_(const char* kont, const char* csta, std::size_t kont_len,
                        std::size_t csta_len);

extern "C" int keywis_(const char* string, std::size_t string_len);

namespace barracuda::swan {
namespace {

using differential::command::Outputs;
using differential::command::Session;

constexpr int kMxc = 6;
constexpr int kMyc = 5;
constexpr int kMsc = 4;
constexpr int kMdc = 3;
// SWREAD's MPTST.
constexpr int kMptst = 50;
// Room for the point past XYTST(LXYTST) and a margin, which must stay as
// the sentinel set.
constexpr int kRoom = 2 * kMptst + 8;
constexpr int kSentinel = -77;

// The arrays RETSTP takes: a regular grid of 6 by 5 points, of which (2,3)
// and (6,5) are inactive.
struct Arrays {
    std::vector<int> xytst = std::vector<int>(kRoom, kSentinel);
    std::vector<int> kgrpnt = std::vector<int>(static_cast<std::size_t>(kMxc) * kMyc);
    std::vector<int> kgrbnd = std::vector<int>(4, 0);
    std::vector<float> xcgrid = std::vector<float>(static_cast<std::size_t>(kMxc) * kMyc);
    std::vector<float> ycgrid = std::vector<float>(static_cast<std::size_t>(kMxc) * kMyc);
    std::vector<float> spcsig = std::vector<float>(kMsc);
    std::vector<float> spcdir = std::vector<float>(static_cast<std::size_t>(kMdc) * 6);

    Arrays() {
        int index = 2;
        for (int iy = 1; iy <= kMyc; ++iy) {
            for (int ix = 1; ix <= kMxc; ++ix) {
                const auto k = static_cast<std::size_t>((iy - 1) * kMxc + ix - 1);
                const bool inactive = (ix == 2 && iy == 3) || (ix == kMxc && iy == kMyc);
                kgrpnt[k] = inactive ? 1 : index++;
                xcgrid[k] = 100.F * static_cast<float>(ix) + 0.25F * static_cast<float>(iy);
                ycgrid[k] = 50.F * static_cast<float>(iy) - 3.125F * static_cast<float>(ix);
            }
        }
        for (int is = 0; is < kMsc; ++is) {
            spcsig[static_cast<std::size_t>(is)] = 0.3F * static_cast<float>(is + 1);
        }
        for (std::size_t id = 0; id < spcdir.size(); ++id) {
            spcdir[id] = 0.1F * static_cast<float>(id);
        }
    }

    void record(Outputs& outputs) const {
        for (std::size_t i = 0; i < xytst.size(); ++i) {
            outputs.add("XYTST(" + std::to_string(i + 1) + ")", xytst[i]);
        }
    }
};

// XP and YP of an inactive point are undefined in SWAN when the points are
// grid indices: zeroing the stack that RETSTP's frame takes makes them 0,
// as in the port.
[[gnu::noinline]] void scrub_stack() {
    std::array<char, std::size_t{64} << 10U> bytes{};
    explicit_bzero(bytes.data(), bytes.size());
}

// The regular grid, which a node computes from global column mxf and row
// myf; SWREAD sets NPTST to 0 before RETSTP.
void regular(model::Modules& m, int mxf = 1, int myf = 1) {
    m.swcomm2.optg = 1;
    m.swcomm3.mxc = kMxc;
    m.swcomm3.myc = kMyc;
    m.swcomm3.mcgrd = kMxc * kMyc - 1;
    m.swcomm3.msc = kMsc;
    m.swcomm3.mdc = kMdc;
    m.swcomm2.xoffs = 1000.5F;
    m.swcomm2.yoffs = -20.25F;
    m.m_parall.mxf = mxf;
    m.m_parall.myf = myf;
    m.m_parall.mxcgl = kMxc + mxf - 1;
    m.m_parall.mycgl = kMyc + myf - 1;
    m.swcomm4.nptst = 0;
}

// An unstructured grid of 10 vertices.
void unstructured(model::Modules& m) {
    regular(m);
    m.swcomm2.optg = 5;
    m.swcomm3.mcgrd = 1;
    auto& g = m.swangriddata;
    g.nverts = 10;
    g.xcugrd.allocate({g.nverts});
    g.ycugrd.allocate({g.nverts});
    for (int k = 1; k <= g.nverts; ++k) {
        g.xcugrd(k) = 12.5F * static_cast<float>(k);
        g.ycugrd(k) = -7.75F * static_cast<float>(k);
    }
}

class Retstp : public differential::command::SessionTest {
protected:
    // Reads the TEST command's POINTS, the first item of the input, which
    // KEYWIS takes, and RETSTP with lxytst, SWREAD's IPP*MPTST.
    void expect_reads(
        std::string input, std::string_view what,
        std::function<void(model::Modules&)> setup = [](model::Modules& m) { regular(m); },
        int lxytst = 2 * kMptst) {
        Session session;
        session.input = std::move(input);
        session.setup = std::move(setup);
        session.swan = [lxytst](Outputs& outputs) {
            Arrays a;
            nwline_();
            inkeyw_("REQ", " ", 3, 1);
            (void)keywis_("POI", 3);
            int length = lxytst;
            scrub_stack();
            retstp_(&length, a.xytst.data(), a.kgrpnt.data(), a.kgrbnd.data(), a.xcgrid.data(),
                    a.ycgrid.data(), a.spcsig.data(), a.spcdir.data());
            a.record(outputs);
        };
        session.port = [lxytst](model::Modules& m, fortran::Io& io, Outputs& outputs) {
            Arrays a;
            nwline(m, io);
            inkeyw(m, io, "REQ", " ");
            (void)keywis(m, io, "POI");
            retstp(m, io, lxytst, a.xytst.data(), a.kgrpnt.data(), a.kgrbnd.data(), a.xcgrid.data(),
                   a.ycgrid.data(), a.spcsig.data(), a.spcdir.data());
            a.record(outputs);
        };
        expect_same(session, what);
    }
};

// The grid indices of count active points, row after row from (0,0) on,
// and round again.
std::string indices(int count) {
    std::string text;
    for (int i = 0; count > 0; ++i) {
        const int ix = i % kMxc;
        const int iy = (i / kMxc) % kMyc;
        if ((ix == 1 && iy == 2) || (ix == kMxc - 1 && iy == kMyc - 1)) {
            continue;
        }
        text += " " + std::to_string(ix) + " " + std::to_string(iy);
        --count;
    }
    return text;
}

TEST_F(Retstp, GridIndices) {
    expect_reads("POI IJ 0 0 3 2 5 3 0 4\n", "active points");
    expect_reads("POI 2 1 4 4\n", "IJ by default");
    expect_reads("POI ij 1 1 &\n 2 2\n", "lower case, on a continuation line");
    expect_reads("POI IJ I=3 J=1\n", "named indices");
    expect_reads("POI\n", "no points");
    expect_reads("POI IJ 1 1 -1 4 4\n", "a negative index ends the list");
}

TEST_F(Retstp, InactivePoints) {
    expect_reads("POI IJ 1 2 5 4 2 2\n", "inactive points");
    expect_reads("POI IJ 6 0 0 5 9 9 3 3\n", "points off the grid");
    expect_reads("POI IJ 4\n", "a point without J");
    expect_reads("POI IJ 1 1 2 2\n", "points off the part of the grid a node computes",
                 [](model::Modules& m) { regular(m, 3, 2); });
}

TEST_F(Retstp, TooManyPoints) {
    expect_reads("POI IJ" + indices(kMptst) + "\n", "50 points");
    expect_reads("POI IJ" + indices(kMptst + 1) + "\n", "51 points");
    expect_reads("POI IJ" + indices(kMptst + 3) + "\n", "53 points");
}

TEST_F(Retstp, UnknownKeyword) {
    expect_reads("POI QQ 1 1 2 2\n", "an unknown keyword reads indices");
}

// Before the bottom, RETSTP reports the error and reads grid indices, as
// LOCGRI starts false, whatever keyword follows POINTS.
TEST_F(Retstp, BeforeTheBottom) {
    const auto no_bottom = [](model::Modules& m) {
        regular(m);
        m.swcomm3.mcgrd = 1;
    };
    expect_reads("POI IJ 1 1 2 2\n", "indices before the bottom", no_bottom);
    expect_reads("POI XY 1 1 2 2\n", "XY before the bottom", no_bottom);
    expect_reads("POI IJ\n", "no points before the bottom", no_bottom);
}

TEST_F(Retstp, Unstructured) {
    expect_reads("POI IJ 3 7 0 12 10\n", "vertices", unstructured, kMptst);
    std::string many = "POI IJ";
    for (int k = 0; k < kMptst + 2; ++k) {
        many += " " + std::to_string(k % 10 + 1);
    }
    expect_reads(many + "\n", "51 vertices", unstructured, kMptst);
}

TEST_F(Retstp, AppendsToPointSets) {
    expect_reads("POI IJ 1 1\n", "after another point set", [](model::Modules& m) {
        regular(m);
        model::Opsdat set;
        set.psname = "EARLIER";
        set.pstype = "P";
        set.mip = 1;
        set.xp.allocate({1});
        set.yp.allocate({1});
        set.xp(1) = 3.5F;
        set.yp(1) = -4.5F;
        m.outp_data.fops.push_back(std::move(set));
        m.outp_data.lops = true;
    });
}

TEST_F(Retstp, Files) {
    expect_reads("POI IJ 1 1 2 3 PAR 'par.out' S1D 's1d.out' S2D 's2d.out'\n", "the three files");
    expect_reads("POI IJ 1 1 PAR S1D S2D\n", "the files' default names");
    expect_reads("POI IJ 4 2 S2D 'only2d'\n", "S2D alone");
    expect_reads("POI IJ 1 1 S1D 'one' PAR 'par'\n", "PAR after S1D, which RETSTP does not read");
    expect_reads("POI IJ 1 1 2 3 PAR 'par' S1D 's1' S2D 's2'\n",
                 "a nonstationary run in spherical coordinates with Sswell and a current",
                 [](model::Modules& m) {
                     regular(m);
                     m.swcomm3.nstatm = 1;
                     m.ocpcomm4.itmopt = 3;
                     m.swcomm4.kspher = 1;
                     m.swcomm3.iwcap = 8;
                     m.swcomm3.icur = 1;
                 });
    expect_reads("POI IJ 3 7 PAR 'par' S1D 's1' S2D 's2'\n", "vertices", unstructured, kMptst);
    expect_reads("POI IJ 1 1 PAR 'par' S1D 's1' S2D 's2'\n", "a parallel run's file names",
                 [](model::Modules& m) {
                     regular(m);
                     m.m_parall.parll = true;
                     m.m_parall.inode = 7;
                 });
    const auto stopping = [](model::Modules& m) {
        regular(m);
        m.ocpcomm4.leverr = 4;
    };
    expect_reads("POI IJ 1 1 PAR 'par'\n", "PAR in a run that has to stop", stopping);
    expect_reads("POI IJ 1 1 S1D 's1'\n", "S1D in a run that has to stop", stopping);
    expect_reads("POI IJ 1 1 S2D 's2'\n", "S2D in a run that has to stop", stopping);
}

// The regular grid, with the offsets that its coordinates are relative to
// already set, and the box around it.
void offsets(model::Modules& m) {
    regular(m);
    m.swcomm2.lxoffs = true;
    m.swcomm3.xcgmin = 100.F;
    m.swcomm3.xcgmax = 600.F;
    m.swcomm3.ycgmin = 30.F;
    m.swcomm3.ycgmax = 250.F;
}

TEST_F(Retstp, Coordinates) {
    // The grid's point (ix,iy) is at (100 ix + 0.25 iy, 50 iy - 3.125 ix)
    // from the offsets (1000.5, -20.25).
    expect_reads("POI XY 1250.5 99.75 1400.5 150. 1100.75 25.\n", "points inside the grid",
                 offsets);
    expect_reads("POI XY 3000. 2000. 1250.5 99.75\n", "a point outside the grid and its box",
                 offsets);
    expect_reads("POI XY 1150.5 20. 1250.5 99.75\n", "a point outside the grid, inside its box",
                 offsets);
    expect_reads("POI XY 1201. 129.\n", "a point at an inactive grid point", offsets);
    expect_reads("POI XY 1250.5 99.75 S1D 's1'\n", "points in coordinates with a file", offsets);
    expect_reads("POI XY 1250.5 99.75 1400.5 150.\n", "points in coordinates with test output",
                 [](model::Modules& m) {
                     offsets(m);
                     m.ocpcomm4.itest = 30;
                 });
}

TEST_F(Retstp, Trace) {
    expect_reads("POI IJ 1 1 2 3\n", "with trace and test output", [](model::Modules& m) {
        regular(m);
        m.ocpcomm4.itrace = 3;
        m.ocpcomm4.ltrace = true;
        m.ocpcomm4.itest = 30;
    });
}

}  // namespace
}  // namespace barracuda::swan
