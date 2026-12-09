// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBRBOT, with its internal FIT2, against the reference: the mean depths
// and bottom spectra of the points of a computational grid over a depth grid
// with sand waves.
// - The bottom spectrum from the BRAGG command's file, or computed in regions
//   of 1 to 16 points a side, so that the FFTs take each of FFTPACK's
//   factors: 2, 3, 4, 5 and the general one.
// - Depth grids rotated or not, with exception values at scattered points and
//   in a block that empties the regions of the points over it, or of one row
//   along x, where FIT2 has no plane to fit, so that SWBRBOT reports a failed
//   FFT.
// - Points inside the depth grid, at its edges, just outside it (within a
//   tenth of a mesh) and beyond, inactive points (KGRPNT 1), and the vertices
//   of an unstructured grid.
// - DPMEAN and FB unallocated, or allocated and full of other values.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/swbrbot.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

// gfortran's name for the module procedure.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swanbraggscat_MOD_swbrbot();
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

namespace barracuda::swan {
namespace {

constexpr float kException = -99.F;
// PRINT, PRTEST and the screen of both sides, for MSGERR's messages.
constexpr int kPrintUnit = 41;

struct Trial {
    const char* name;
    int nreg;  // PBRAG(1)
    int mkx = 0;  // the file's bottom spectrum, MKX + 1 by MKY + 1 points; none if 0
    int mky = 0;
    bool one_row = false;
    float alpg = 0.F;  // the depth grid's direction, degrees
    bool allocated = false;
    bool unstructured = false;
};

const Trial kTrials[] = {
    {.name = "fft 1", .nreg = 1},
    {.name = "fft 2", .nreg = 2, .alpg = 20.F, .allocated = true},
    {.name = "fft 3", .nreg = 3, .alpg = -35.F, .unstructured = true},
    {.name = "fft 4", .nreg = 4},
    {.name = "fft 5", .nreg = 5, .alpg = 20.F},
    {.name = "fft 6", .nreg = 6, .alpg = 120.F, .allocated = true},
    {.name = "fft 7", .nreg = 7, .alpg = 20.F, .unstructured = true},
    {.name = "fft 8", .nreg = 8, .alpg = -160.F},
    {.name = "fft 9", .nreg = 9, .alpg = 20.F},
    {.name = "fft 10", .nreg = 10, .allocated = true},
    {.name = "fft 11", .nreg = 11, .alpg = 75.F},
    {.name = "fft 12", .nreg = 12, .alpg = 20.F, .unstructured = true},
    {.name = "fft 13", .nreg = 13},
    {.name = "fft 15", .nreg = 15, .alpg = 20.F},
    {.name = "fft 16", .nreg = 16, .alpg = 200.F, .allocated = true},
    {.name = "file 8x8", .nreg = 3, .mkx = 8, .mky = 8, .alpg = 20.F},
    {.name = "file 12x6", .nreg = 5, .mkx = 12, .mky = 6, .allocated = true, .unstructured = true},
    {.name = "file 5x9", .nreg = 7, .mkx = 5, .mky = 9, .alpg = -35.F},
    {.name = "one row, fft 4", .nreg = 4, .one_row = true},
    {.name = "one row, fft 5", .nreg = 5, .one_row = true, .unstructured = true},
    {.name = "one row, file", .nreg = 3, .mkx = 6, .mky = 6, .one_row = true},
};

// Spectral densities of the bottom (m4) from 1E-4 to 1E3, more of them small.
float density(std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float u = unit(rng);
    return 1.E3F * (u * u) * (u * u) + 1.E-4F;
}

// Input grid 1, of the depths: 32 by 24 points 2.5 by 3 m apart, or one row
// of 32 at y = 0, with depths on a slope under sand waves, and exception
// values at about 3% of the points and in a block of 6 by 6 points.
void depth_grid(model::Modules& m, const Trial& t, std::mt19937& rng) {
    auto& c2 = m.swcomm2;
    const int mxg = 32;
    const int myg = t.one_row ? 1 : 24;
    c2.igtype(1) = 1;
    c2.mxg(1) = mxg;
    c2.myg(1) = myg;
    c2.xpg(1) = t.one_row ? 0.F : 100.F;
    c2.ypg(1) = t.one_row ? 0.F : -50.F;
    c2.alpg(1) = t.alpg * m.swcomm3.degrad;
    c2.cospg(1) = math::cos(c2.alpg(1));
    c2.sinpg(1) = math::sin(c2.alpg(1));
    c2.dxg(1) = 2.5F;
    c2.dyg(1) = 3.F;
    c2.excfld(1) = kException;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float pi2 = m.swcomm3.pi2;
    auto& depth = m.m_genarr.depth;
    depth.allocate({static_cast<fortran::Index>(mxg) * myg});
    for (int iy = 1; iy <= myg; ++iy) {
        for (int ix = 1; ix <= mxg; ++ix) {
            const float xg = static_cast<float>(ix - 1) * c2.dxg(1);
            const float yg = static_cast<float>(iy - 1) * c2.dyg(1);
            const float waves = 0.4F * math::sin(pi2 * xg / 11.F) * math::cos(pi2 * yg / 17.F) +
                                0.15F * math::sin((pi2 * (xg + yg)) / 6.5F);
            float d = 4.F + 0.08F * xg + waves + 0.05F * (unit(rng) - 0.5F);
            const bool block = ix >= 4 && ix <= 9 && iy >= 4 && iy <= 9;
            if (block || unit(rng) < 0.03F) {
                d = kException;
            }
            depth(ix + (iy - 1) * mxg) = d;
        }
    }
}

// Where (u, v), in meshes of the depth grid from its origin, is in the world.
struct Point {
    float x;
    float y;
};
Point world(const model::Modules& m, float u, float v) {
    const auto& c2 = m.swcomm2;
    const float xg = u * c2.dxg(1);
    const float yg = v * c2.dyg(1);
    return {c2.xpg(1) + (c2.cospg(1) * xg - c2.sinpg(1) * yg),
            c2.ypg(1) + (c2.sinpg(1) * xg + c2.cospg(1) * yg)};
}

// The computational grid: a point at each (u, v) of the lists below, which
// lie inside the depth grid, in the block of exceptions, at its edges, within
// a tenth of a mesh outside them or beyond; every seventh point inactive.
// Returns MCGRD.
int computational_grid(model::Modules& m, const Trial& t) {
    const auto& c2 = m.swcomm2;
    const auto mx = static_cast<float>(c2.mxg(1));
    const auto my = static_cast<float>(c2.myg(1));
    const std::vector<float> us{-0.5F, -0.05F,    0.4F,     2.7F,       6.2F,      9.1F,
                                15.5F, mx - 1.5F, mx - 1.F, mx - 0.95F, mx - 0.85F};
    const std::vector<float> vs =
        t.one_row
            ? std::vector<float>{0.F, 0.5F}
            : std::vector<float>{-0.3F, -0.07F, 1.2F, 6.6F, 12.4F, my - 1.F, my - 0.92F, my - 0.8F};
    auto& c3 = m.swcomm3;
    auto& g = m.m_genarr;
    c3.mxc = static_cast<int>(us.size());
    c3.myc = static_cast<int>(vs.size());
    g.xcgrid.allocate({c3.mxc, c3.myc});
    g.ycgrid.allocate({c3.mxc, c3.myc});
    g.kgrpnt.allocate({c3.mxc, c3.myc});
    int ic = 1;
    int n = 0;
    for (int iy = 1; iy <= c3.myc; ++iy) {
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            const Point p = world(m, us[static_cast<std::size_t>(ix - 1)],
                                  vs[static_cast<std::size_t>(iy - 1)]);
            g.xcgrid(ix, iy) = p.x;
            g.ycgrid(ix, iy) = p.y;
            g.kgrpnt(ix, iy) = ++n % 7 == 0 ? 1 : ++ic;
        }
    }
    int mcgrd = ic;
    if (t.unstructured) {
        // Vertices inside the depth grid, in the block, at an edge and outside.
        const std::vector<Point> uv{{3.3F, 2.2F}, {7.F, 7.F},    {mx - 1.F, 0.F},
                                    {-1.F, 4.F},  {20.5F, 1.5F}, {11.F, my - 1.F}};
        auto& grid = m.swangriddata;
        grid.nverts = static_cast<int>(uv.size());
        grid.xcugrd.allocate({grid.nverts});
        grid.ycugrd.allocate({grid.nverts});
        for (int iv = 1; iv <= grid.nverts; ++iv) {
            const Point at = uv[static_cast<std::size_t>(iv - 1)];
            const Point p = world(m, at.x, t.one_row ? 0.F : at.y);
            grid.xcugrd(iv) = p.x;
            grid.ycugrd(iv) = p.y;
        }
        mcgrd = std::max(mcgrd, grid.nverts);
    }
    return mcgrd;
}

// The bottom spectrum of the BRAGG command: from its file, MKX + 1 by MKY + 1
// points at the file's intervals, or computed in regions of NREG by NREG
// points, which SWREAD makes the size of the spectrum.
void bragg(model::Modules& m, const Trial& t, std::mt19937& rng) {
    auto& b = m.swanbraggscat;
    m.swcomm3.ibrag = 1;
    m.swcomm3.pbrag(1) = static_cast<float>(t.nreg);
    m.swcomm3.pbrag(2) = 5.F;
    if (t.mkx == 0) {
        b.mkbx = t.nreg;
        b.mkby = t.nreg;
        return;
    }
    b.mkbx = t.mkx + 1;
    b.mkby = t.mky + 1;
    b.dkbx = 0.21F;
    b.dkby = 0.17F;
    b.botspc.allocate({b.mkbx, b.mkby});
    for (int jk = 1; jk <= b.mkby; ++jk) {
        for (int ik = 1; ik <= b.mkbx; ++ik) {
            b.botspc(ik, jk) = density(rng);
        }
    }
}

// What the trials cover, from the reference's results.
struct Coverage {
    int outside = 0;  // active points outside the depth grid: DPMEAN stays 0
    int empty = 0;  // points whose region holds only exceptions
    int spectra = 0;  // points with a computed spectrum
    int copies = 0;  // points with the file's spectrum
    int singular = 0;  // points with a depth and no spectrum (FIT2 failed)
    int failures = 0;  // trials that report a failed FFT
};

bool nonzero(const model::Modules& m, int ic) {
    const auto& fb = m.swanbraggscat.fb;
    for (fortran::Index j = fb.lbound(1); j <= fb.ubound(1); ++j) {
        for (fortran::Index i = fb.lbound(0); i <= fb.ubound(0); ++i) {
            if (fb(i, j, ic) != 0.F) {
                return true;
            }
        }
    }
    return false;
}

void count(const model::Modules& after, const Trial& t, int mcgrd, Coverage& c) {
    const auto& dpmean = after.swanbraggscat.dpmean;
    // Point 1 is the inactive ones' and holds nothing.
    for (int ic = 2; ic <= mcgrd; ++ic) {
        if (dpmean(ic) == 0.F) {
            ++c.outside;
        } else if (dpmean(ic) == kException) {
            ++c.empty;
        } else if (!nonzero(after, ic)) {
            ++c.singular;
        } else if (t.mkx == 0) {
            ++c.spectra;
        } else {
            ++c.copies;
        }
    }
}

TEST(Swbrbot, MatchesReference) {
    differential::PrintUnit print(kPrintUnit, "swbrbot_test", "trials");
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Coverage covered;
    int k = 0;
    for (const Trial& t : kTrials) {
        model::Modules m{};
        auto& c3 = m.swcomm3;
        c3.pi = 4.F * math::atan(1.F);
        c3.pi2 = 2.F * c3.pi;
        c3.degrad = c3.pi / 180.F;
        auto& o4 = m.ocpcomm4;
        o4.printf = kPrintUnit;
        o4.prtest = kPrintUnit;
        o4.screen = kPrintUnit;
        o4.maxerr = 4;
        // TRACE's call, with ITRACE 0, writes nothing.
        o4.ltrace = k % 4 == 1;
        depth_grid(m, t, rng);
        c3.mcgrd = computational_grid(m, t);
        bragg(m, t, rng);
        if (t.allocated) {
            auto& b = m.swanbraggscat;
            b.dpmean.allocate({c3.mcgrd}, -7.F);
            b.fb.allocate({b.mkbx, b.mkby, c3.mcgrd}, -7.F);
        }

        differential::store(m);
        swbrbot(m, print.io());
        __swanbraggscat_MOD_swbrbot();
        model::Modules after{};
        differential::load(after);
        const auto where = testing::Message() << t.name;
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
        const auto [port, reference] = print.appended();
        EXPECT_EQ(port, reference) << where;
        if (reference.find("Fourier transform") != std::string::npos) {
            ++covered.failures;
        }
        count(after, t, c3.mcgrd, covered);
        ++k;
    }
    // Every kind of point occurs, and FIT2 fails at the last point of the
    // one-point regions of "fft 1" and of both one-row grids with an FFT.
    EXPECT_GT(covered.outside, 500);
    EXPECT_GT(covered.empty, 10);
    EXPECT_GT(covered.spectra, 600);
    EXPECT_GT(covered.copies, 150);
    EXPECT_GT(covered.singular, 90);
    EXPECT_EQ(covered.failures, 3);
}

}  // namespace
}  // namespace barracuda::swan
