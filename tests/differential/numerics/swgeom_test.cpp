// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWGEOM against the reference, at every point of the corpus grids in all
// four sweeps, with the stencils SWOMPU builds:
// - the rotated 250 m outer grid and the 50 m inner grid of the study, whose
//   stencil differences carry the rounding of the grid coordinates;
// - a curvilinear grid, the same rotated grid with its points displaced;
// - the one-dimensional transect, along x and turned;
// - a spherical regular grid, with stencils of 5, 7 and 13 points, some of
//   them outside the grid, for the cosines of latitude;
// - a repeating spherical grid, which takes the geometry from DX and DY
//   instead of the coordinates, in two and one dimensions.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <numbers>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/swgeom.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swgeom_(float* rdx, float* rdy, const float* xcgrid, const float* ycgrid,
                        const int* swpdir);

namespace barracuda::swan {
namespace {

constexpr int micmax = model::Swcomm3::micmax;
constexpr float pi = std::numbers::pi_v<float>;

struct Grid {
    int mxc = 0;
    int myc = 0;
    std::vector<float> x;
    std::vector<float> y;
};

// The points of a regular grid as SWREAD computes them, relative to an
// origin that READXY has moved to (0, 0).
Grid regular(int mxc, int myc, float alpc, float dx, float dy) {
    const float cospc = math::cos(alpc);
    const float sinpc = math::sin(alpc);
    Grid grid{.mxc = mxc, .myc = myc, .x = {}, .y = {}};
    for (int j = 1; j <= myc; ++j) {
        for (int i = 1; i <= mxc; ++i) {
            const auto fi = static_cast<float>(i - 1);
            const auto fj = static_cast<float>(j - 1);
            grid.x.push_back(((cospc * fi) * dx) - ((sinpc * fj) * dy));
            grid.y.push_back(((sinpc * fi) * dx) + ((cospc * fj) * dy));
        }
    }
    return grid;
}

// The stencil SWOMPU builds around (ix, iy) for sweep swpdir and the
// propagation scheme propsc, with points outside the grid marked by a
// KCGRD of 1, or wrapped around in x on a repeating grid.
void stencil(model::Modules& m, const Grid& grid, int ix, int iy, int swpdir, int propsc) {
    const int ksx = swpdir == 1 || swpdir == 4 ? -1 : 1;
    const int ksy = swpdir <= 2 ? -1 : 1;
    constexpr std::array<std::array<int, 2>, micmax> offsets = {{{0, 0},
                                                                 {1, 0},
                                                                 {0, 1},
                                                                 {0, -1},
                                                                 {-1, 0},
                                                                 {2, 0},
                                                                 {0, 2},
                                                                 {3, 0},
                                                                 {0, 3},
                                                                 {1, 1},
                                                                 {1, -1},
                                                                 {-1, -1},
                                                                 {-1, 1}}};
    auto& c3 = m.swcomm3;
    c3.icmax = propsc == 1 ? 5 : (propsc == 2 ? 7 : 13);
    for (int ic = 1; ic <= c3.icmax; ++ic) {
        const auto& offset = offsets.at(static_cast<std::size_t>(ic - 1));
        int jx = ix + (offset[0] * ksx);
        const int jy = iy + (offset[1] * ksy);
        if (m.swcomm4.kreptx > 0) {
            jx = jx < 1 ? jx + grid.mxc : (jx > grid.mxc ? jx - grid.mxc : jx);
        }
        c3.ixcgrd(ic) = jx;
        c3.iycgrd(ic) = jy;
        const bool inside = jx >= 1 && jx <= grid.mxc && jy >= 1 && jy <= grid.myc;
        c3.kcgrd(ic) = inside ? (jx - 1) + ((jy - 1) * grid.mxc) + 2 : 1;
    }
}

// Runs port and reference at every point of the grid whose stencil SWOMPU
// would pass to SWGEOM, in every sweep, and returns the first difference.
std::string compare(model::Modules& m, const Grid& grid, int propsc, int& calls) {
    for (int swpdir = 1; swpdir <= 4; ++swpdir) {
        for (int iy = 1; iy <= grid.myc; ++iy) {
            for (int ix = 1; ix <= grid.mxc; ++ix) {
                stencil(m, grid, ix, iy, swpdir, propsc);
                if (m.swcomm3.kcgrd(2) <= 1 || (!m.swcomm3.oned && m.swcomm3.kcgrd(3) <= 1)) {
                    continue;
                }
                differential::store(m);
                fortran::Io io;
                std::array<float, micmax> rdx{};
                rdx.fill(-7.F);
                std::array<float, micmax> rdy = rdx;
                std::array<float, micmax> rdx_ref = rdx;
                std::array<float, micmax> rdy_ref = rdx;
                swgeom(m, io, rdx.data(), rdy.data(), grid.x.data(), grid.y.data(), swpdir);
                swgeom_(rdx_ref.data(), rdy_ref.data(), grid.x.data(), grid.y.data(), &swpdir);
                ++calls;

                const auto where = [&](const char* what, const std::string& diff) {
                    std::ostringstream text;
                    text << what << " at (" << ix << ", " << iy << ") in sweep " << swpdir << ": "
                         << diff;
                    return text.str();
                };
                std::string diff = differential::mismatches<float>(rdx, rdx_ref);
                if (!diff.empty()) {
                    return where("RDX", diff);
                }
                diff = differential::mismatches<float>(rdy, rdy_ref);
                if (!diff.empty()) {
                    return where("RDY", diff);
                }
                model::Modules after{};
                differential::load(after);
                const auto state = differential::differences(m, after);
                if (!state.empty()) {
                    return where("module state", state.front());
                }
            }
        }
    }
    return {};
}

model::Modules cartesian(float alpc, float dx, float dy) {
    model::Modules m{};
    m.swcomm3.cospc = math::cos(alpc);
    m.swcomm3.sinpc = math::sin(alpc);
    m.swcomm3.dx = dx;
    m.swcomm3.dy = dy;
    m.swcomm3.degrad = pi / 180.F;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    return m;
}

TEST(Swgeom, StudyRegularGrids) {
    // CGRID REGULAR ... -100.5223 5000. 3000. 20 12 and 1500. 1200. 30 24.
    const float alpc = -100.5223F * (pi / 180.F);
    constexpr std::array<std::array<int, 3>, 2> grids = {{{21, 13, 250}, {31, 25, 50}}};
    for (const auto& [mxc, myc, dx] : grids) {
        const auto spacing = static_cast<float>(dx);
        const Grid grid = regular(mxc, myc, alpc, spacing, spacing);
        model::Modules m = cartesian(alpc, spacing, spacing);
        m.swcomm3.mxc = mxc;
        m.swcomm3.myc = myc;
        int calls = 0;
        EXPECT_EQ(compare(m, grid, 1, calls), "") << "grid of " << dx << " m";
        EXPECT_EQ(calls, 4 * (mxc - 1) * (myc - 1));
    }
}

TEST(Swgeom, CurvilinearGrid) {
    const float alpc = 0.3F;
    Grid grid = regular(24, 18, alpc, 120.F, 80.F);
    std::mt19937 rng(34);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> shift(-15.F, 15.F);
    for (std::size_t i = 0; i < grid.x.size(); ++i) {
        grid.x[i] = grid.x[i] + shift(rng);
        grid.y[i] = grid.y[i] + shift(rng);
    }
    model::Modules m = cartesian(0.F, 0.F, 0.F);
    m.swcomm2.optg = 3;
    m.swcomm3.mxc = grid.mxc;
    m.swcomm3.myc = grid.myc;
    int calls = 0;
    EXPECT_EQ(compare(m, grid, 3, calls), "");
    EXPECT_EQ(calls, 4 * 23 * 17);
}

TEST(Swgeom, Transect) {
    // CGRID REGULAR 0. 0. 0. 800. 0. 80 0, and the same transect turned by
    // 40 degrees, whose differences are no longer exact.
    for (const float alpc : {0.F, 40.F * (pi / 180.F)}) {
        const Grid grid = regular(81, 1, alpc, 10.F, 0.F);
        model::Modules m = cartesian(alpc, 10.F, 0.F);
        m.swcomm3.mxc = grid.mxc;
        m.swcomm3.myc = grid.myc;
        m.swcomm3.oned = true;
        int calls = 0;
        EXPECT_EQ(compare(m, grid, 1, calls), "") << "angle " << alpc;
        EXPECT_EQ(calls, 4 * 80);
    }
}

TEST(Swgeom, SphericalGrid) {
    // CGRID REGULAR 4.2 51.7 15 2. 1.5 20 15, so that READXY moves the
    // origin to (4.2, 51.7).
    const float alpc = 15.F * (pi / 180.F);
    const Grid grid = regular(21, 16, alpc, 0.1F, 0.1F);
    for (int propsc = 1; propsc <= 3; ++propsc) {
        model::Modules m = cartesian(alpc, 0.1F, 0.1F);
        m.swcomm3.mxc = grid.mxc;
        m.swcomm3.myc = grid.myc;
        m.swcomm2.xoffs = 4.2F;
        m.swcomm2.yoffs = 51.7F;
        m.swcomm4.kspher = 1;
        m.swcomm4.rearth = 2.E7F / pi;
        m.swcomm4.lendeg = (m.swcomm4.rearth * pi) / 180.F;
        for (int ic = 1; ic <= micmax; ++ic) {
            m.swcomm3.coslat(ic) = 0.25F * static_cast<float>(ic);
        }
        int calls = 0;
        EXPECT_EQ(compare(m, grid, propsc, calls), "") << "PROPSC " << propsc;
        EXPECT_EQ(calls, 4 * 20 * 15);
    }
}

TEST(Swgeom, RepeatingSphericalGrid) {
    // CGRID REGULAR 0. -78. 0. 360. 156. 72 26 with COORDINATES SPHERICAL
    // REPEATING, in two dimensions and, on its first row, in one.
    for (const bool oned : {false, true}) {
        const int myc = oned ? 1 : 27;
        const Grid grid = regular(72, myc, 0.F, 5.F, 6.F);
        model::Modules m = cartesian(0.F, 5.F, 6.F);
        m.swcomm3.mxc = grid.mxc;
        m.swcomm3.myc = grid.myc;
        m.swcomm3.oned = oned;
        m.swcomm2.yoffs = -78.F;
        m.swcomm4.kspher = 1;
        m.swcomm4.kreptx = 1;
        m.swcomm4.rearth = 2.E7F / pi;
        m.swcomm4.lendeg = (m.swcomm4.rearth * pi) / 180.F;
        int calls = 0;
        EXPECT_EQ(compare(m, grid, 1, calls), "") << (oned ? "1-D" : "2-D");
        EXPECT_EQ(calls, oned ? 4 * 72 : 4 * 72 * 26);
    }
}

TEST(Swgeom, RotatedRepeatingGrid) {
    // KREPTX with a rotated grid on a plane, to cover the rotation in each
    // sweep with and without ONED.
    const float alpc = -100.5223F * (pi / 180.F);
    for (const bool oned : {false, true}) {
        const int myc = oned ? 1 : 5;
        const Grid grid = regular(9, myc, alpc, 250.F, 125.F);
        model::Modules m = cartesian(alpc, 250.F, 125.F);
        m.swcomm3.mxc = grid.mxc;
        m.swcomm3.myc = grid.myc;
        m.swcomm3.oned = oned;
        m.swcomm4.kreptx = 1;
        int calls = 0;
        EXPECT_EQ(compare(m, grid, 1, calls), "") << (oned ? "1-D" : "2-D");
        EXPECT_EQ(calls, oned ? 4 * 9 : 4 * 9 * 4);
    }
}

}  // namespace
}  // namespace barracuda::swan
