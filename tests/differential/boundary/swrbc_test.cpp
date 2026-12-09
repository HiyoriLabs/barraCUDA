// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWRBC against the reference, from SWINIT's state: the input fields on a
// structured grid with dry points, interpolated from regular input grids,
// or with Bragg scattering's mean depths; currents limited to the shallow
// water wave speed, reported to the ERRPTS file; a grid error; the vertices
// of an unstructured grid, from input grids and from values given at the
// vertices, serial and in a subdomain; and the columns COMPDA shares when
// quantities are off, with setup and the surface breaking options that
// reset whole columns; and the test output.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "boundary/swrbc.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swrbc_(float* compda);

namespace barracuda::swan {
namespace {

constexpr float kException = -99.F;
constexpr int kErrpts = 34;

struct Inputs {
    int mxc = 5;
    int myc = 4;
    // Vertices of an unstructured grid, which SWRBC visits after the
    // structured grid.
    int nverts = 0;
    bool parll = false;
    // Quantities given at the vertices (IGTYPE 3) rather than on an input
    // grid.
    bool at_vertices = false;
    bool variable = true;
    // Every quantity in its own columns, as SWREAD assigns them, or the
    // shared column 1 of SWINIT.
    bool own_columns = true;
    // The previous and next time levels in column 1, which SWAN never
    // does, so that SWRBC leaves them out.
    bool one_level = false;
    int icur = 1;
    int ibrag = 0;
    int errpts = kErrpts;
    int lsetup = 0;
    int isurf = 0;
    float pturbv2 = 0.01F;
    bool grid_error = false;
    float wlev = 0.3F;
    int itest = 0;
    int intes = 0;
};

// The geometry of input grid igrid, rotated by alpha, with mxg by myg
// values in arr, some of them exceptions; arr has room for the elements
// SWAN reads past the end.
void input_grid(model::Modules& m, std::mt19937& rng, int igrid, float alpha,
                fortran::Array<float, 1>& arr, float low, float high) {
    model::Swcomm2& c2 = m.swcomm2;
    const int mxg = 6;
    const int myg = 5;
    c2.igtype(igrid) = 1;
    c2.mxg(igrid) = mxg;
    c2.myg(igrid) = myg;
    c2.xpg(igrid) = -40.F;
    c2.ypg(igrid) = -30.F;
    c2.dxg(igrid) = 50.F;
    c2.dyg(igrid) = 40.F;
    c2.alpg(igrid) = alpha;
    c2.cospg(igrid) = math::cos(alpha);
    c2.sinpg(igrid) = math::sin(alpha);
    c2.excfld(igrid) = kException;
    std::uniform_real_distribution<float> value(low, high);
    std::bernoulli_distribution exception(0.08);
    arr.allocate({(mxg * (myg + 2)) + 2});
    for (int i = 1; i <= arr.size(); ++i) {
        arr(i) = exception(rng) ? kException : value(rng);
    }
}

// The fields at the vertices: nverts values in a global numbering of
// 2 * nverts vertices when parll.
void vertex_values(std::mt19937& rng, int count, fortran::Array<float, 1>& arr, float low,
                   float high) {
    std::uniform_real_distribution<float> value(low, high);
    arr.allocate({count});
    for (int i = 1; i <= count; ++i) {
        arr(i) = value(rng);
    }
}

model::Modules state(const Inputs& s, std::mt19937& rng) {
    model::Modules m = differential::sides::swan_defaults();
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& g = m.m_genarr;
    c3.mxc = s.mxc;
    c3.myc = s.myc;
    c3.icur = s.icur;
    c3.ibrag = s.ibrag;
    c3.lsetup = s.lsetup;
    c3.isurf = s.isurf;
    c3.psurf(2) = 0.73F;
    c3.pturbv(2) = s.pturbv2;
    c3.wlev = s.wlev;
    m.ocpcomm4.itest = s.itest;
    m.swcomm4.intes = s.intes;
    m.swcomm1.errpts = s.errpts;
    m.m_parall.parll = s.parll;
    m.m_parall.mxf = 3;
    m.m_parall.myf = 2;
    c2.cosvc = math::cos(0.4F);
    c2.sinvc = math::sin(0.4F);
    c2.coswc = math::cos(-1.1F);
    c2.sinwc = math::sin(-1.1F);
    c2.varfr = s.variable;
    c2.varwi = s.variable;
    c2.varwlv = s.variable;
    c2.varast = s.variable;
    c2.varnpl = s.variable;
    c2.vartur = s.variable;
    c2.varmud = s.variable;
    c2.varaice = s.variable;
    c2.varhice = s.variable;
    c2.varhss = s.variable;
    c2.vartss = s.variable;
    c2.vardss = s.variable;
    if (s.own_columns) {
        int column = c3.mcmvar;
        for (int* j :
             {&c3.jfrc2,  &c3.jfrc3,  &c3.justar, &c3.jzel,   &c3.jastd2, &c3.jastd3, &c3.jmudl1,
              &c3.jmudl2, &c3.jmudl3, &c3.jnpla2, &c3.jnpla3, &c3.jturb2, &c3.jturb3, &c3.jgamma,
              &c3.jaice2, &c3.jaice3, &c3.jhice2, &c3.jhice3, &c3.jsetup, &c3.jdpsav, &c3.jhss2,
              &c3.jhss3,  &c3.jtss2,  &c3.jtss3,  &c3.jdss2,  &c3.jdss3,  &c3.jpbot}) {
            *j = ++column;
        }
        c3.mcmvar = column;
    }
    if (s.one_level) {
        for (int* j : {&c3.jdp1, &c3.jdp3, &c3.jvx1, &c3.jvy1, &c3.jvx3, &c3.jvy3, &c3.jwlv1,
                       &c3.jwlv3, &c3.jwx3, &c3.jwy3}) {
            *j = 1;
        }
    }

    // The computational grid: wet points numbered from 2 in order, dry ones
    // 1, at random positions in and around the input grids.
    std::bernoulli_distribution dry(0.2);
    std::uniform_real_distribution<float> x(-80.F, 300.F);
    std::uniform_real_distribution<float> y(-60.F, 200.F);
    g.kgrpnt.allocate({s.mxc, s.myc});
    g.xcgrid.allocate({s.mxc, s.myc});
    g.ycgrid.allocate({s.mxc, s.myc});
    int mcgrd = 1;
    for (int iy = 1; iy <= s.myc; ++iy) {
        for (int ix = 1; ix <= s.mxc; ++ix) {
            g.kgrpnt(ix, iy) = dry(rng) ? 1 : ++mcgrd;
            g.xcgrid(ix, iy) = x(rng);
            g.ycgrid(ix, iy) = y(rng);
        }
    }
    if (s.grid_error) {
        g.kgrpnt(2, 1) = 0;
        g.kgrpnt(s.mxc, s.myc) = mcgrd + 5;
    }
    c3.mcgrd = std::max(mcgrd, s.nverts);

    // Shallow depths and strong currents, so that some are limited.
    input_grid(m, rng, 1, 0.F, g.depth, -1.F, 6.F);
    input_grid(m, rng, 2, 0.3F, g.uxb, -9.F, 9.F);
    input_grid(m, rng, 3, 0.3F, g.uyb, -9.F, 9.F);
    input_grid(m, rng, 4, -0.2F, g.fric, 0.01F, 0.1F);
    input_grid(m, rng, 5, 0.F, g.wxi, -20.F, 20.F);
    input_grid(m, rng, 6, 0.F, g.wyi, -20.F, 20.F);
    input_grid(m, rng, 7, 1.2F, g.wlevl, -2.F, 2.F);
    input_grid(m, rng, 10, 0.F, g.astdf, -5.F, 5.F);
    input_grid(m, rng, 11, 0.F, g.nplaf, 0.F, 50.F);
    input_grid(m, rng, 12, 0.F, g.turbf, 0.F, 0.2F);
    input_grid(m, rng, 13, 0.F, g.mudlf, 0.F, 2.F);
    input_grid(m, rng, 14, 0.F, g.aicef, 0.F, 1.F);
    input_grid(m, rng, 15, 0.F, g.hicef, 0.F, 3.F);
    input_grid(m, rng, 16, 0.F, g.hssf, 0.F, 4.F);
    input_grid(m, rng, 17, 0.F, g.tssf, 1.F, 12.F);
    input_grid(m, rng, 18, 0.F, g.dssf, 0.F, 360.F);
    if (s.ibrag != 0) {
        vertex_values(rng, c3.mcgrd, m.swanbraggscat.dpmean, 0.1F, 8.F);
    }

    // The unstructured grid: with values at the vertices, the odd input
    // grids hold them instead (IGTYPE 3), in the global numbering when
    // parll.
    m.swangriddata.nverts = s.nverts;
    if (s.nverts > 0) {
        model::SwanGriddata& gd = m.swangriddata;
        gd.xcugrd.allocate({s.nverts});
        gd.ycugrd.allocate({s.nverts});
        gd.ivertg.allocate({s.nverts});
        for (int i = 1; i <= s.nverts; ++i) {
            gd.xcugrd(i) = x(rng);
            gd.ycugrd(i) = y(rng);
            gd.ivertg(i) = (2 * s.nverts) + 1 - (2 * i);
        }
        if (s.at_vertices) {
            const int count = s.parll ? 2 * s.nverts : s.nverts;
            vertex_values(rng, count, g.depth, -1.F, 6.F);
            vertex_values(rng, count, g.uyb, -9.F, 9.F);
            vertex_values(rng, count, g.wxi, -20.F, 20.F);
            vertex_values(rng, count, g.wlevl, -2.F, 2.F);
            vertex_values(rng, count, g.nplaf, 0.F, 50.F);
            vertex_values(rng, count, g.mudlf, 0.F, 2.F);
            vertex_values(rng, count, g.hicef, 0.F, 3.F);
            vertex_values(rng, count, g.tssf, 1.F, 12.F);
            for (const int igrid : {1, 3, 5, 7, 11, 13, 15, 17}) {
                c2.igtype(igrid) = 3;
            }
        }
    }
    return m;
}

std::string compare(const std::string& name, const Inputs& s, std::uint32_t seed) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> compda_port;
    std::vector<float> compda_ref;
    differential::sides::Case c;
    c.setup = [&] {
        std::mt19937 rng(seed);
        m = state(s, rng);
        std::uniform_real_distribution<float> value(-3.F, 3.F);
        compda_port.resize(static_cast<std::size_t>(m.swcomm3.mcgrd) *
                           static_cast<std::size_t>(m.swcomm3.mcmvar));
        for (float& v : compda_port) {
            v = value(rng);
        }
        compda_ref = compda_port;
    };
    c.reference = [&] {
        differential::store(m);
        swrbc_(compda_ref.data());
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swrbc(port_after, io, compda_port.data());
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string compda = differential::mismatches<float>(compda_port, compda_ref);
        if (!compda.empty()) {
            report += "COMPDA: " + compda + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

TEST(Swrbc, StructuredGrid) {
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        Inputs s;
        s.mxc = 4 + static_cast<int>(seed);
        s.myc = 3 + static_cast<int>(seed % 3);
        EXPECT_EQ(compare("seed" + std::to_string(seed), s, seed), "");
    }
}

TEST(Swrbc, BraggScatteringDepths) {
    Inputs s;
    s.ibrag = 1;
    EXPECT_EQ(compare("structured", s, 11), "");
    s.nverts = 7;
    EXPECT_EQ(compare("unstructured", s, 12), "");
}

TEST(Swrbc, CurrentsWithoutTheErrorFile) {
    Inputs s;
    s.errpts = 0;
    EXPECT_EQ(compare("errpts0", s, 21), "");
    s.nverts = 9;
    s.mxc = 0;
    s.myc = 0;
    EXPECT_EQ(compare("unstructured", s, 22), "");
}

TEST(Swrbc, NoCurrentOrConstantFields) {
    Inputs s;
    s.icur = 0;
    s.variable = false;
    s.own_columns = false;
    EXPECT_EQ(compare("shared_columns", s, 31), "");
    s.own_columns = true;
    s.pturbv2 = -1.F;
    EXPECT_EQ(compare("own_columns", s, 32), "");
}

TEST(Swrbc, OneTimeLevel) {
    Inputs s;
    s.one_level = true;
    EXPECT_EQ(compare("structured", s, 81), "");
    s.mxc = 0;
    s.myc = 0;
    s.nverts = 10;
    EXPECT_EQ(compare("unstructured", s, 82), "");
}

TEST(Swrbc, TurbulenceFromAnInputGrid) {
    Inputs s;
    s.pturbv2 = -1.F;
    EXPECT_EQ(compare("structured", s, 41), "");
    // SVALQI does not take values at the vertices on a structured grid.
    s.mxc = 0;
    s.myc = 0;
    s.nverts = 8;
    s.at_vertices = true;
    EXPECT_EQ(compare("vertices", s, 42), "");
}

TEST(Swrbc, GridError) {
    Inputs s;
    s.grid_error = true;
    EXPECT_EQ(compare("error", s, 51), "");
}

TEST(Swrbc, SetupAndSurfaceBreaking) {
    for (const int isurf : {1, 6, 7}) {
        Inputs s;
        s.lsetup = 1;
        s.isurf = isurf;
        EXPECT_EQ(compare("isurf" + std::to_string(isurf), s, 60 + isurf), "");
    }
}

TEST(Swrbc, TestOutput) {
    Inputs s;
    s.itest = 100;
    EXPECT_EQ(compare("itest", s, 91), "");
    s.icur = 0;
    s.itest = 0;
    s.intes = 30;
    EXPECT_EQ(compare("intes", s, 92), "");
}

TEST(Swrbc, UnstructuredGrid) {
    for (const bool parll : {false, true}) {
        for (const bool at_vertices : {false, true}) {
            Inputs s;
            s.mxc = 0;
            s.myc = 0;
            s.nverts = 12;
            s.parll = parll;
            s.at_vertices = at_vertices;
            s.wlev = -0.5F;
            const std::string name =
                std::string(parll ? "parll" : "serial") + (at_vertices ? "_vertices" : "_grids");
            EXPECT_EQ(compare(name, s, parll ? 71 : 72), "");
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
