// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCINIT against the reference, in a child process each (support/sides.hpp),
// so that its messages and the units it writes are compared too: the wave
// number grid of the scattering from the incoming spectra at the boundary
// (one of which has no energy, one not marked incoming) over the full circle
// and over sectors starting in each quadrant and ending in each of the ranges
// SWAN tells apart, including a sector start on a right angle and an end that
// normalises to 2 pi; a grid the user sets (SCAT's kx and ky bounds, MKXC and
// MKYC), one too coarse for the spectra, and other resolution factors, ALPHA
// and QMAX, one making the QC range too small; no incoming spectra; the lag
// grids of QC surf breaking (ISURF and IGEN 4), with arrays already allocated
// or not; test points on a regular grid and on an unstructured mesh; and
// ITEST 0 and 51 with SCREEN and PRINTF the same unit or not.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swqcinit.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

namespace barracuda::swan {
namespace {

struct Init {
    std::string name;
    // A sector from dir1 to dir2 degrees, or the full circle if they are the
    // same; last, when not zero, replaces the last direction (radians).
    float dir1 = 0.F;
    float dir2 = 0.F;
    float last = 0.F;
    int mkxc = -1;
    int mkyc = -1;
    std::array<float, 7> pscat{1.F, 99999.F, 0.F, 0.F, 0.F, 0.F, 1.F};
    int isurf = 0;
    int igen = 3;
    int itest = 51;
    int optg = 1;
    bool screen_is_printf = false;
    // Boundary points with an incoming spectrum.
    bool incoming = true;
    // KX, KY, XPSC, the lag grids and DISBK0 and DISBK1 allocated already.
    bool allocated = false;
};

constexpr int kMxc = 7;
constexpr int kMyc = 6;

std::string compare(const Init& init) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<int> bgridp;
    std::vector<float> compda;

    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        std::mt19937 rng(4179);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples
        std::uniform_real_distribution<float> unit(0.F, 1.F);
        const bool sector = init.dir1 != init.dir2;
        const test::SpectralGrid grid =
            sector ? test::sector_grid(m, 20, 18, init.dir1, init.dir2, 0.05F, 0.6F)
                   : test::spectral_grid(m, 24, 18, 0.05F, 0.6F);
        auto& c2 = m.swcomm2;
        auto& c3 = m.swcomm3;
        auto& g = m.m_genarr;
        auto& q = m.swanqcm;
        const int mdc = grid.mdc;
        const int msc = grid.msc;
        g.spcsig.allocate({msc});
        for (int is = 1; is <= msc; ++is) {
            g.spcsig(is) = grid.sigma(is);
        }
        g.spcdir.allocate({mdc, 6});
        for (int j = 1; j <= 6; ++j) {
            for (int id = 1; id <= mdc; ++id) {
                g.spcdir(id, j) = grid.dir(id, j);
            }
        }
        if (init.last != 0.F) {
            g.spcdir(mdc, 1) = init.last;
        }

        // A regular grid, all wet but for one point, at depths of 2 to 15 m.
        c2.optg = init.optg;
        c3.mxc = kMxc;
        c3.myc = kMyc;
        g.kgrpnt.allocate({kMxc, kMyc});
        int mcgrd = 1;
        for (int iy = 1; iy <= kMyc; ++iy) {
            for (int ix = 1; ix <= kMxc; ++ix) {
                g.kgrpnt(ix, iy) = ix == 4 && iy == 3 ? 1 : ++mcgrd;
            }
        }
        c3.mcgrd = mcgrd;
        m.m_parall.mcgrdgl = mcgrd;
        c3.depmin = 0.05F;
        c3.mcmvar = 4;
        c3.jdp2 = 3;
        compda.resize(static_cast<std::size_t>(mcgrd) * static_cast<std::size_t>(c3.mcmvar));
        for (float& v : compda) {
            v = 2.F + (13.F * unit(rng));
        }
        const fortran::ArrayView<float, 2> depths(compda.data(), {mcgrd, c3.mcmvar});
        depths(6, c3.jdp2) = 0.01F;

        // The boundary points: the west side, incoming but for one, with the
        // energy of one at zero.
        g.ac2.allocate({mdc, msc, mcgrd});
        c2.nbgrpt = init.incoming ? kMyc : 0;
        bgridp.assign(std::size_t{6} * kMyc, 0);
        const fortran::ArrayView<int, 1> points(bgridp.data(), {fortran::Index{6} * kMyc});
        for (int ib = 1; ib <= kMyc; ++ib) {
            const int ic = g.kgrpnt(1, ib);
            points((6 * ib) - 5) = ic;
            points((6 * ib) - 4) = ib == 2 ? 0 : 1;
            if (ib == 4) {
                continue;
            }
            const std::vector<float> spectrum = test::jonswap(
                m, grid, 0.5F + (2.F * unit(rng)), 0.08F + (0.08F * unit(rng)),
                sector ? 0.5F * (c3.spdir1 + c3.spdir2) : 0.3F, 4.F + (10.F * unit(rng)), rng);
            const fortran::ArrayView<const float, 2> density(spectrum.data(), {mdc, msc});
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    g.ac2(id, is, ic) = density(id, is);
                }
            }
        }

        // Test points: a boundary point and an inner one, or vertices.
        auto& c4 = m.swcomm4;
        c4.nptst = 2;
        if (init.optg == 5) {
            g.xytst.allocate({2});
            g.xytst(1) = 9;
            g.xytst(2) = g.kgrpnt(1, 3);
        } else {
            g.xytst.allocate({4});
            g.xytst(1) = 3;
            g.xytst(2) = 2;
            g.xytst(3) = 1;
            g.xytst(4) = 5;
        }

        c3.pnums(2) = 0.05F;
        for (int i = 1; i <= 7; ++i) {
            c3.pscat(i) = init.pscat[static_cast<std::size_t>(i - 1)];
        }
        q.mkxc = init.mkxc;
        q.mkyc = init.mkyc;
        c3.iqcm = 1;
        c3.isurf = init.isurf;
        c3.igen = init.igen;
        m.ocpcomm4.itest = init.itest;
        if (init.screen_is_printf) {
            m.ocpcomm4.screen = m.ocpcomm4.printf;
        }
        if (init.allocated) {
            for (fortran::Array<float, 1>* a : {&q.kx, &q.ky, &q.xpd, &q.ypd, &q.kxd, &q.kyd}) {
                a->allocate({400}, -5.F);
            }
            q.xpsc.allocate({64}, -5.F);
            q.disbk0.allocate({mcgrd}, -5.F);
            q.disbk1.allocate({mcgrd}, -5.F);
        }
    };
    c.reference = [&] {
        differential::store(m);
        __swanqcm_MOD_swqcinit(bgridp.data(), compda.data());
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swqcinit(port_after, io, bgridp.data(), compda.data());
    };
    c.differences = [&] {
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(init.name, c);
}

TEST(Swqcinit, FullCircle) {
    EXPECT_EQ(compare({.name = "full-circle"}), "");
    EXPECT_EQ(compare({.name = "quiet", .itest = 0}), "");
    EXPECT_EQ(compare({.name = "unstructured", .optg = 5}), "");
    EXPECT_EQ(compare({.name = "no-incoming", .incoming = false}), "");
}

TEST(Swqcinit, Sectors) {
    constexpr float kNearZero = -1.E-8F;
    for (const auto& [dir1, dir2, last] :
         std::vector<std::array<float, 3>>{{30.F, 150.F, 0.F},
                                           {30.F, 240.F, 0.F},
                                           {30.F, 300.F, 0.F},
                                           {90.F, 170.F, 0.F},
                                           {120.F, 250.F, 0.F},
                                           {120.F, 330.F, 0.F},
                                           {120.F, 330.F, kNearZero},
                                           {200.F, 330.F, 0.F},
                                           {200.F, 330.F, kNearZero},
                                           {300.F, 60.F, 0.F},
                                           {300.F, 150.F, 0.F},
                                           {300.F, 200.F, 0.F}}) {
        const std::string name = "sector-" + std::to_string(static_cast<int>(dir1)) + "-" +
                                 std::to_string(static_cast<int>(dir2)) +
                                 (last != 0.F ? "-last" : "");
        EXPECT_EQ(compare({.name = name, .dir1 = dir1, .dir2 = dir2, .last = last}), "");
    }
}

TEST(Swqcinit, UserSettings) {
    EXPECT_EQ(compare({.name = "user-grid",
                       .mkxc = 20,
                       .mkyc = 16,
                       .pscat = {1.F, 99999.F, -0.3F, -0.25F, 0.6F, 0.5F, 1.F}}),
              "");
    EXPECT_EQ(compare({.name = "coarse", .mkxc = 4, .mkyc = 3}), "");
    EXPECT_EQ(compare({.name = "resolution", .pscat = {1.5F, 99999.F, 0.F, 0.F, 0.F, 0.F, 2.5F}}),
              "");
    EXPECT_EQ(compare({.name = "qmax", .pscat = {1.F, 0.05F, 0.F, 0.F, 0.F, 0.F, 1.F}}), "");
    EXPECT_EQ(compare({.name = "small-range", .pscat = {0.01F, 99999.F, 0.F, 0.F, 0.F, 0.F, 1.F}}),
              "");
}

TEST(Swqcinit, SurfBreaking) {
    EXPECT_EQ(compare({.name = "surf", .isurf = 1, .igen = 4}), "");
    EXPECT_EQ(
        compare({.name = "surf-screen-is-print", .isurf = 1, .igen = 4, .screen_is_printf = true}),
        "");
    EXPECT_EQ(compare({.name = "surf-user-grid",
                       .mkxc = 20,
                       .mkyc = 16,
                       .pscat = {1.F, 99999.F, -0.3F, -0.25F, 0.6F, 0.5F, 1.F},
                       .isurf = 1,
                       .igen = 4}),
              "");
    EXPECT_EQ(compare({.name = "allocated",
                       .mkxc = 20,
                       .mkyc = 16,
                       .isurf = 1,
                       .igen = 4,
                       .allocated = true}),
              "");
    EXPECT_EQ(compare({.name = "breaking-without-gen4", .isurf = 1}), "");
}

}  // namespace
}  // namespace barracuda::swan
