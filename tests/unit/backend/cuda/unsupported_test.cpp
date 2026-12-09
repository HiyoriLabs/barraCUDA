// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/unsupported.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "backend/cuda/mdia.hpp"
#include "fortran/io.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"

namespace barracuda::backend::cuda {
namespace {

std::unique_ptr<model::Modules> stationary() {
    auto m = std::make_unique<model::Modules>();
    m->swcomm3.mdc = 36;
    m->swcomm3.msc = 34;
    return m;
}

// The arrays that SWCOMP starts the CUDA backend on, for m's spectra on a grid
// of 4 by 3 points: their indices run from 2, at 52° north and 10 m deep,
// with SWRBC's -1 at the dummy point, and no action density.
struct Arrays {
    explicit Arrays(model::Modules& m) {
        auto& c3 = m.swcomm3;
        c3.mxc = 4;
        c3.myc = 3;
        c3.mcgrd = (c3.mxc * c3.myc) + 1;
        c3.jdp2 = 2;
        c3.mcmvar = 2;
        const auto points = static_cast<std::size_t>(c3.mxc) * static_cast<std::size_t>(c3.myc);
        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        kgrpnt.resize(points);
        for (std::size_t k = 0; k < points; ++k) {
            kgrpnt[k] = static_cast<int>(k) + 2;
        }
        ycgrid.assign(points, 52.F);
        compda.assign(mcgrd * 2, 10.F);
        depth(1) = -1.F;
        ac2.assign(static_cast<std::size_t>(c3.mdc * c3.msc) * mcgrd, 0.F);
    }

    // DEP2 at index k.
    float& depth(int k) { return compda[compda.size() / 2 + static_cast<std::size_t>(k - 1)]; }

    swan::Computation computation() {
        swan::Computation c;
        c.ac2 = ac2.data();
        c.compda = compda.data();
        c.kgrpnt = kgrpnt.data();
        c.ycgrid = ycgrid.data();
        return c;
    }

    std::vector<int> kgrpnt;
    std::vector<float> ycgrid;
    std::vector<float> compda;
    std::vector<float> ac2;
};

// A regular input grid igrid of mxg by myg points at 50 m, with its field.
void input_grid(model::Modules& m, int igrid, int mxg, int myg, fortran::Array<float, 1>& field) {
    auto& c2 = m.swcomm2;
    c2.igtype(igrid) = 1;
    c2.mxg(igrid) = mxg;
    c2.myg(igrid) = myg;
    c2.dxg(igrid) = 50.F;
    c2.dyg(igrid) = 50.F;
    field.allocate({static_cast<fortran::Index>(mxg) * myg}, 5.F);
}

// QC scattering by depth (SCAT 1) on a 24 by 16 grid, set up as SWQCINIT
// sets it up for a coherent region of ncoz points.
std::unique_ptr<model::Modules> scattering(int ncoz = 12) {
    auto m = stationary();
    auto& c3 = m->swcomm3;
    auto& q = m->swanqcm;
    c3.iqcm = 1;
    c3.igen = 3;
    c3.ddir = 0.17453292F;
    c3.frintf = 0.1F;
    m->m_parall.mxcgl = 24;
    m->m_parall.mycgl = 16;
    input_grid(*m, 1, 24, 16, m->m_genarr.depth);
    q.mkxc = 25;
    q.mkyc = 25;
    q.kx.allocate({q.mkxc});
    q.ky.allocate({q.mkyc});
    for (int i = 1; i <= q.mkxc; ++i) {
        q.kx(i) = -0.25F + (0.02F * static_cast<float>(i - 1));
        q.ky(i) = -0.25F + (0.02F * static_cast<float>(i - 1));
    }
    q.ncoz = ncoz;
    q.mxd = 1;
    q.myd = 1;
    const float ln2 = math::log(2.F);
    const auto log2 = [ln2](int n) {
        return static_cast<int>(math::log(static_cast<float>(n)) / ln2);
    };
    // In unsigned arithmetic, which wraps as SWQCINIT's int products do.
    q.lenwft = static_cast<int>(2U * static_cast<unsigned>(ncoz) * static_cast<unsigned>(ncoz));
    q.lensav = 2 * (2 * ncoz + log2(ncoz) + 4);
    q.lenwfd = 2 * q.mxd * q.myd;
    q.lensvd = 2 * q.mxd + log2(q.mxd) + 2 * q.myd + log2(q.myd) + 8;
    return m;
}

TEST(Unsupported, NamesNothingTheDeviceRuns) {
    EXPECT_EQ(unsupported(*stationary()), "");
}

std::unique_ptr<model::Modules> on_a_mesh() {
    auto m = stationary();
    m->swcomm2.optg = 5;
    return m;
}

// Why the device refuses a mesh with the options that set gives it.
std::string mesh_refusal(void (*set)(model::Modules&)) {
    const auto m = on_a_mesh();
    set(*m);
    return unsupported(*m);
}

// An unstructured grid runs on the device with the options that its cases
// verify there: no wind or GEN3 WESTH with Wu's drag, DIA, the triads of
// DCTA, Battjes and Janssen's breaking and JONSWAP's friction.
TEST(Unsupported, RunsAnUnstructuredGridWithTheOptionsItsCasesVerify) {
    const auto m = on_a_mesh();
    EXPECT_EQ(unsupported(*m), "");
    auto& c3 = m->swcomm3;
    c3.iwind = 5;
    c3.idrag = 1;
    c3.iwcap = 7;
    c3.iquad = 2;
    c3.itriad = 5;
    m->m_snl3.tcoll = true;
    c3.isurf = 1;
    c3.ibot = 1;
    c3.icur = 1;
    c3.pnums(8) = 1.F;
    EXPECT_EQ(unsupported(*m), "");
}

// The options that no case verifies on a mesh yet, in the groups of
// unverified_on_meshes: the vertex's plumbing, source terms and spherical
// coordinates, and what no case can reach on a mesh.
// A change that lifts one deletes its line from its group's test, and adds
// beside that test one that a mesh runs it.

// The vertex's plumbing. SWTRCF runs at a vertex on the device too, apart
// from the dams of d'Angremond and Van der Meer, whose transmission it writes
// (NamesTheSweepsOutputOnAMesh).
TEST(Unsupported, RunsObstaclesOnAMesh) {
    const auto m = on_a_mesh();
    m->swcomm3.numobs = 1;
    EXPECT_EQ(unsupported(*m), "");
}

// SIGEXPL's SOLMT1 and STRSSB run at a vertex on the device too.
TEST(Unsupported, RunsSigexplOnAMesh) {
    const auto m = on_a_mesh();
    m->swcomm3.icur = 1;
    m->swcomm3.itfre = 1;
    m->swcomm3.pnums(8) = 2.F;
    EXPECT_EQ(unsupported(*m), "");
}

// The mud's KSCIP2 runs at a vertex on the device too.
TEST(Unsupported, RunsMudOnAMesh) {
    const auto m = on_a_mesh();
    m->swcomm3.imud = 1;
    EXPECT_EQ(unsupported(*m), "");
}

// At a negative DEPMIN, an unstructured grid's depths are its vertices', by
// number: it allocates KGRPNT empty, whatever MXC and MYC hold.
TEST(Unsupported, ChecksAMeshsVerticesAtANegativeDepmin) {
    const auto m = on_a_mesh();
    auto& c3 = m->swcomm3;
    c3.mxc = 4;
    c3.myc = 1;
    c3.mcgrd = 4;
    c3.jdp2 = 2;
    c3.mcmvar = 2;
    std::vector<float> compda(8, 10.F);
    compda[5] = -1.F;
    std::vector<float> ac2(static_cast<std::size_t>(c3.mdc * c3.msc) * 4, 0.F);
    swan::Computation computation;
    computation.compda = compda.data();
    computation.ac2 = ac2.data();
    c3.depmin = -0.5F;
    EXPECT_EQ(unsupported(*m, computation), "");
    c3.depmin = -2.F;
    EXPECT_EQ(unsupported(*m, computation), "wet grid points of non-positive depth");
}

// The quasi-coherent model, whose QCSOURCE a vertex calls on the host only:
// its scattering, and GEN4, its own generation, named before the source
// terms' options.
TEST(Unsupported, NamesTheQuasiCoherentModelOnAMesh) {
    const auto scattering = on_a_mesh();
    scattering->swcomm3.iqcm = 2;
    EXPECT_EQ(unsupported(*scattering), "the quasi-coherent model on an unstructured grid");

    const auto gen4 = on_a_mesh();
    gen4->swcomm3.igen = 4;
    gen4->swcomm3.iwind = 3;
    EXPECT_EQ(unsupported(*gen4), "the quasi-coherent model on an unstructured grid");
}

// The exact quadruplets, which the device runs at a regular grid's points
// only: no deck verifies them at a mesh's vertices yet.
TEST(Unsupported, NamesTheExactQuadrupletsOnAMesh) {
    for (const int iquad : {51, 52, 53}) {
        const auto m = on_a_mesh();
        m->swcomm3.iquad = iquad;
        EXPECT_EQ(unsupported(*m), "the exact quadruplets (QUAD 51 to 53) on an unstructured grid")
            << "QUAD " << iquad;
    }
}

// One vertex inside a fan of three cells, whose centroids go round it
// counterclockwise, or clockwise.
void one_inner_vertex(model::Modules& m, bool counterclockwise) {
    using model::SwanGridobjects;
    m.swangriddata.nverts = 1;
    auto& grid = m.swangridobjects.gridobject;
    grid.vert_grid.allocate({1});
    grid.cell_grid.allocate({3});
    const std::array<std::array<float, 2>, 3> centroids = {{{1.F, 0.F}, {0.F, 1.F}, {-1.F, -1.F}}};
    for (int c = 1; c <= 3; ++c) {
        const auto& xy = centroids.at(static_cast<std::size_t>(c - 1));
        grid.cell_grid(c).attr(SwanGridobjects::cellcx) = xy[0];
        grid.cell_grid(c).attr(SwanGridobjects::cellcy) = xy[1];
    }
    model::Verttype& v = grid.vert_grid(1);
    v.noc = 3;
    for (int jc = 1; jc <= 3; ++jc) {
        const int here = counterclockwise ? jc : 4 - jc;
        const int next = counterclockwise ? jc % 3 + 1 : (here == 1 ? 3 : here - 1);
        v.cell(jc).atti(SwanGridobjects::cellid) = here;
        v.cell(jc).atti(SwanGridobjects::nextcell) = next;
    }
}

// SwanGradDepthorK and SwanGradVel warn in PRINT of a vertex off the
// boundary whose centroid dual has no positive area, with refraction or a
// frequency shift; the device can't.
TEST(Unsupported, NamesACentroidDualOfNoPositiveArea) {
    const auto inward = on_a_mesh();
    one_inner_vertex(*inward, true);
    inward->swcomm3.irefr = 1;
    EXPECT_EQ(unsupported(*inward), "");

    const auto outward = on_a_mesh();
    one_inner_vertex(*outward, false);
    EXPECT_EQ(unsupported(*outward), "");
    outward->swcomm3.itfre = 1;
    EXPECT_EQ(unsupported(*outward), "a centroid dual of no positive area on an unstructured grid");
    outward->swangridobjects.gridobject.vert_grid(1).atti(model::SwanGridobjects::vmarker) = 1;
    EXPECT_EQ(unsupported(*outward), "");
}

// SwanCompUnstruc's diffraction parameters and SWBIPM's biphase of De Wit go
// through the backend, which gives the device's sweeps what they read.
TEST(Unsupported, RunsDiffractionAndTheBiphaseOfDeWitOnAMesh) {
    const auto m = on_a_mesh();
    auto& c3 = m->swcomm3;
    c3.mcgrd = 30;
    c3.idiffr = 1;
    for (auto* a : {&m->m_diffr.difparam, &m->m_diffr.difpardx, &m->m_diffr.difpardy}) {
        a->allocate({c3.mcgrd});
    }
    EXPECT_EQ(unsupported(*m), "");
    c3.idiffr = 0;
    c3.ibiph = 3;
    EXPECT_EQ(unsupported(*m), "");
}

// What a mesh's sweeps write, which only the serial mode runs there: the
// split sweep has no mesh path. Below TEST level 5 and away from obstacles, a
// test point's vertex writes only its own part of SWTSDA, which the host
// fetches before PLTSRC; from level 5, SWLTA writes there too.
TEST(Unsupported, NamesTheSweepsOutputOnAMesh) {
    const auto m = on_a_mesh();
    m->swcomm4.nptst = 2;
    EXPECT_EQ(sweep_output(*m), "");
    m->ocpcomm4.itest = 5;
    EXPECT_EQ(sweep_output(*m), "test points");
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_FALSE(split_admits(*m));

    // SWTRCF writes at a test point at any level, near obstacles.
    const auto near = on_a_mesh();
    near->swcomm4.nptst = 2;
    near->swcomm3.numobs = 1;
    EXPECT_EQ(sweep_output(*near), "test points");
}

// A block's slot holds FBD, the bottom spectrum that SWFB interpolates at a
// vertex for Bragg scattering above IBRAG 1.
TEST(Unsupported, RunsBraggScatteringAboveIbrag1OnAMesh) {
    const auto m = on_a_mesh();
    auto& c3 = m->swcomm3;
    auto& bragg = m->swanbraggscat;
    c3.mcgrd = 5;
    bragg.mkbx = 2;
    bragg.mkby = 2;
    bragg.fb.allocate({2, 2, c3.mcgrd});
    for (const int ibrag : {2, 3}) {
        c3.ibrag = ibrag;
        EXPECT_EQ(unsupported(*m), "") << "IBRAG " << ibrag;
    }
}

// Source terms and spherical coordinates run on a mesh: the cases of their
// section of tests/corpus/unstructured.py verify them on the device.
TEST(Unsupported, RunsTheSourceTermsAndSphericalCoordinatesOnAMesh) {
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm4.kspher = 1; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iwind = 3; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.iwind = 5;
                  m.swcomm3.idrag = 2;
              }),
              "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.iwind = 5;
                  m.swcomm3.idrag = 1;
                  m.swcomm3.pwind(31) = 1.F;
              }),
              "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iwcap = 1; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iquad = 1; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iquad = 3; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iquad = 8; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.itriad = 5;
                  m.m_snl3.tcoll = false;
              }),
              "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.itriad = 1; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.isurf = 2; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.ibot = 2; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.ibiph = 2; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.isurf = 1;
                  m.swcomm3.ifrsrf = 1;
                  // Which the check of the moments' tails on every grid reads.
                  m.m_genarr.spcsig.allocate({m.swcomm3.msc});
                  m.m_genarr.spcsig.fill(1.F);
              }),
              "");
}

// Vegetation, turbulence and sea ice run on a mesh: SOURCE reads their fields
// at a vertex from COMPDA's columns, as at a grid point (the unstructured
// set's vegetation, turbulence and seaice).
TEST(Unsupported, RunsVegetationTurbulenceAndSeaIceOnAMesh) {
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.iveg = 1;
                  m.swcomm3.ilmax = 3;
              }),
              "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iturbv = 1; }), "");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.iice = 6; }), "");
}

// Bragg scattering of IBRAG 1 runs on a mesh: SWBRAGG1 reads the bottom
// spectra that SWBRBOT and SWFBXY make at every vertex, in FBDXY, which the
// backend uploads as for a regular grid (unstructured/bragg).
TEST(Unsupported, RunsBraggScatteringOfIbrag1OnAMesh) {
    const auto m = on_a_mesh();
    auto& c3 = m->swcomm3;
    c3.ibrag = 1;
    c3.mcgrd = 4;
    m->swanbraggscat.fbdxy.allocate({c3.mdc, c3.mdc, c3.msc, c3.mcgrd});
    EXPECT_EQ(unsupported(*m), "");
}

// PROP FLUXLIM runs on a mesh: SWAN limits the fluxes only in ACTION, on a
// regular grid, and the CDD of 0 that it sets reaches the vertex's STRSD as a
// grid point's (unstructured/fluxlim).
TEST(Unsupported, RunsTheFluxLimiterOnAMesh) {
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.irefr = 1;
                  m.swcomm4.propfl = 1;
                  m.swcomm3.pnums(6) = 0.F;
              }),
              "");
}

// FIL runs on a mesh, where SwanCompUnstruc transports nothing in frequency
// space for it and solves no system, on both backends alike
// (unstructured/filter).
TEST(Unsupported, RunsTheFilterSchemeInFrequencySpaceOnAMesh) {
    EXPECT_EQ(mesh_refusal([](model::Modules& m) {
                  m.swcomm3.icur = 1;
                  m.swcomm3.itfre = 1;
                  m.swcomm3.pnums(8) = 3.F;
              }),
              "");
}

// What no case can reach on a mesh: SWACC's criterion, which no command
// chooses, and what SWAN rejects there unless the command comes before CGRID.
TEST(Unsupported, NamesWhatNoCaseReachesOnAMesh) {
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.pnums(21) = 2.F; }),
              "the stopping criterion of SWACC (PNUMS(21) 2) on an unstructured grid");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.lsetup = 1; }),
              "wave-induced set-up on an unstructured grid");
    EXPECT_EQ(mesh_refusal([](model::Modules& m) { m.swcomm3.lsrfb = true; }),
              "surf beat's bound waves on an unstructured grid");
}

// What the sweep writes, which the split sweep or the diagnostic image's
// serial mode runs: beside a dam of d'Angremond and Van der Meer, at test
// points, or at every point from TEST level 10, for TRACE and to the ERRPTS
// file.
TEST(Unsupported, NamesTheSweepsOutput) {
    const auto m = stationary();
    EXPECT_EQ(sweep_output(*m), "");
    m->swcomm3.numobs = 1;
    m->m_obsta.fobstac.resize(1);
    m->m_obsta.fobstac[0].trtype = 2;
    EXPECT_EQ(sweep_output(*m), "the transmission of d'Angremond and Van der Meer");
    m->swcomm4.nptst = 1;
    EXPECT_EQ(sweep_output(*m), "test points");
    m->swcomm1.errpts = 1;
    EXPECT_EQ(sweep_output(*m), "the ERRPTS file of TEST");
    m->ocpcomm4.itrace = 1;
    EXPECT_EQ(sweep_output(*m), "TRACE");
    m->ocpcomm4.itest = 9;
    EXPECT_EQ(sweep_output(*m), "TRACE");
    m->ocpcomm4.itest = 10;
    EXPECT_EQ(sweep_output(*m), "TEST level 10 (the GPU runs levels below 10)");
    EXPECT_EQ(unsupported(*m), "");
}

// The split sweep runs the sweeps that write only at test points, and runs
// the test points on their own where they write during the sweep: from
// TEST level 5, or near obstacles.
TEST(Unsupported, SplitsTheSweepsThatWriteAtTestPointsAlone) {
    const auto m = stationary();
    EXPECT_FALSE(split_admits(*m));
    m->swcomm4.nptst = 2;
    m->ocpcomm4.itest = 4;
    EXPECT_TRUE(split_admits(*m));
    EXPECT_FALSE(split_writes(*m));
    m->swcomm3.numobs = 1;
    EXPECT_TRUE(split_writes(*m));
    m->swcomm3.numobs = 0;
    m->ocpcomm4.itest = 5;
    EXPECT_TRUE(split_writes(*m));
    m->ocpcomm4.itest = 9;
    EXPECT_TRUE(split_admits(*m));
    m->ocpcomm4.itest = 10;
    EXPECT_FALSE(split_admits(*m));
    m->ocpcomm4.itest = 1;
    m->ocpcomm4.itrace = 1;
    EXPECT_FALSE(split_admits(*m));
    m->ocpcomm4.itrace = 0;
    m->swcomm1.errpts = 1;
    EXPECT_FALSE(split_admits(*m));
    m->swcomm1.errpts = 0;
    // Without test points, a dam of d'Angremond and Van der Meer.
    m->swcomm4.nptst = 0;
    m->swcomm3.numobs = 1;
    m->m_obsta.fobstac.resize(1);
    EXPECT_FALSE(split_admits(*m));
    m->m_obsta.fobstac[0].trtype = 2;
    EXPECT_TRUE(split_admits(*m));
    m->ocpcomm4.itest = 10;
    EXPECT_FALSE(split_admits(*m));
}

// A grid of nx by ny points, all active, whose KGRPNT numbers them from 2,
// with CROSS empty, and a sweep over all of them.
struct Grid {
    Grid(model::Modules& m, int nx, int ny)
        : mxc(nx),
          kgrpnt(static_cast<std::size_t>(nx * ny)),
          cross(static_cast<std::size_t>(2 * (nx * ny + 1))) {
        m.swcomm3.mxc = nx;
        m.swcomm3.myc = ny;
        m.swcomm3.mcgrd = nx * ny + 1;
        for (int iy = 1; iy <= ny; ++iy) {
            for (int ix = 1; ix <= nx; ++ix) {
                k(ix, iy) = 1 + ix + ((iy - 1) * mxc);
                points.push_back({.ix = ix, .iy = iy});
            }
        }
    }
    int& k(int ix, int iy) {
        const int index = (ix - 1) + ((iy - 1) * mxc);
        return kgrpnt[static_cast<std::size_t>(index)];
    }
    // The obstacle on the link from (ix, iy) to its neighbour below in x
    // (side 1) or y (side 2).
    int& link(int side, int ix, int iy) {
        const int index = (side - 1) + ((k(ix, iy) - 1) * 2);
        return cross[static_cast<std::size_t>(index)];
    }
    std::vector<std::array<int, 2>> writers(const model::Modules& m, int ksx, int ksy) {
        swan::Computation c;
        c.xytst = xytst.data();
        c.kgrpnt = kgrpnt.data();
        c.cross = cross.data();
        return split_writers(m, c, {.ksx = ksx, .ksy = ksy, .points = points});
    }

    int mxc;
    std::vector<int> kgrpnt;
    std::vector<int> cross;
    std::vector<int> xytst;
    std::vector<swan::SweepPoint> points;
};

// Obstacle 1 a dam of d'Angremond and Van der Meer, 2 one that transmits.
void dam_and_breakwater(model::Modules& m) {
    auto& obstacles = m.m_obsta.fobstac;
    obstacles.resize(2);
    obstacles[0].trtype = 2;
    obstacles[1].trtype = 0;
    m.swcomm3.numobs = 2;
}

using Writers = std::vector<std::array<int, 2>>;

// The split sweep runs on their own the points that write during a sweep:
// those whose link to an upwind neighbour crosses a dam of d'Angremond and
// Van der Meer, as SWOMPU takes the links for the sweep's direction, but
// not where SWOMPU stops first, and the test points, before them.
TEST(Unsupported, ListsThePointsThatWriteInASplitSweep) {
    const auto m = stationary();
    dam_and_breakwater(*m);
    Grid g(*m, 4, 3);
    // The dam between (2,2) and (3,2), the breakwater between (2,2) and (2,3).
    g.link(1, 3, 2) = 1;
    g.link(2, 2, 3) = 2;
    // The dam between (4,1) and (4,2) too, with (4,1) inactive: neither
    // (4,1) nor (4,2), whose upwind neighbour it is in the sweeps to
    // positive y, reaches SWTRCF.
    g.link(2, 4, 2) = 1;
    g.k(4, 1) = 1;
    EXPECT_EQ(g.writers(*m, -1, -1), (Writers{{3, 2}}));
    EXPECT_EQ(g.writers(*m, +1, -1), (Writers{{2, 2}}));
    EXPECT_EQ(g.writers(*m, +1, +1), (Writers{{2, 2}}));
    EXPECT_EQ(g.writers(*m, -1, +1), (Writers{{3, 2}}));
    m->swcomm4.nptst = 1;
    g.xytst = {4, 3};
    EXPECT_EQ(g.writers(*m, -1, -1), (Writers{{4, 3}, {3, 2}}));
    m->m_obsta.fobstac[0].trtype = 1;
    EXPECT_EQ(g.writers(*m, -1, -1), (Writers{{4, 3}}));
}

// On a grid that repeats in x, a point at either end has its upwind
// neighbour in x across the seam, so it reaches SWTRCF too; in one
// dimension, a point has no neighbour in y.
TEST(Unsupported, ListsTheWritersAtTheSeamAndInOneDimension) {
    const auto m = stationary();
    dam_and_breakwater(*m);
    Grid g(*m, 4, 3);
    // The dam below (1,2) and (4,2) in y.
    g.link(2, 1, 2) = 1;
    g.link(2, 4, 2) = 1;
    EXPECT_EQ(g.writers(*m, -1, -1), (Writers{{4, 2}}));
    EXPECT_EQ(g.writers(*m, +1, -1), (Writers{{1, 2}}));
    m->swcomm4.kreptx = 1;
    EXPECT_EQ(g.writers(*m, -1, -1), (Writers{{1, 2}, {4, 2}}));
    EXPECT_EQ(g.writers(*m, +1, -1), (Writers{{1, 2}, {4, 2}}));
    m->swcomm4.kreptx = 0;
    Grid line(*m, 4, 1);
    line.link(1, 3, 1) = 1;
    EXPECT_EQ(line.writers(*m, -1, -1), Writers{});
    m->swcomm3.oned = true;
    EXPECT_EQ(line.writers(*m, -1, -1), (Writers{{3, 1}}));
    EXPECT_EQ(line.writers(*m, +1, -1), (Writers{{2, 1}}));
}

// The host runs DIFPAR and SETUPP between the sweeps. DIFPAR writes its
// parameters at every grid point, which SWPREP allocates only for IDIFFR 1.
TEST(Unsupported, RunsDiffractionWithItsParametersAtEveryPointAndSetup) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.mcgrd = 30;
    c3.lsetup = 1;
    c3.idiffr = 1;
    auto& diffr = m->m_diffr;
    for (auto* a : {&diffr.difparam, &diffr.difpardx, &diffr.difpardy}) {
        a->allocate({c3.mcgrd});
    }
    EXPECT_EQ(unsupported(*m), "");
    const std::string other = "diffraction other than IDIFFR 1 with its parameters at every point";
    c3.idiffr = 2;
    EXPECT_EQ(unsupported(*m), other);
    c3.idiffr = 1;
    diffr.difpardy.deallocate();
    diffr.difpardy.allocate({0});
    EXPECT_EQ(unsupported(*m), other);
    c3.idiffr = 0;
    EXPECT_EQ(unsupported(*m), "");
}

// DSPHER, the turning of the rays on a sphere, runs on the device.
TEST(Unsupported, RunsRefractionOnSphericalCoordinates) {
    const auto m = stationary();
    m->swcomm4.kspher = 1;
    m->swcomm3.irefr = 1;
    EXPECT_EQ(unsupported(*m), "");
}

// The triads of every formulation run on the device: LTA, SPB, FTIM and
// DCTA, collinear or not.
TEST(Unsupported, RunsTheTriads) {
    const auto m = stationary();
    for (const int itriad : {1, 2, 3, 5, 11}) {
        m->swcomm3.itriad = itriad;
        for (const bool tcoll : {false, true}) {
            m->m_snl3.tcoll = tcoll;
            EXPECT_EQ(unsupported(*m), "") << "ITRIAD " << itriad << ", TCOLL " << tcoll;
        }
    }
}

// The quadruplets of DIA, implicit (QUAD 1), explicit (QUAD 2), on the
// full circle (QUAD 3) or piecewise constant (QUAD 8), run on the device, as
// MDIA does (RunsMultipleDia).
TEST(Unsupported, RunsTheQuadrupletsOfDia) {
    const auto m = stationary();
    for (const int iquad : {1, 2, 3, 8}) {
        m->swcomm3.iquad = iquad;
        EXPECT_EQ(unsupported(*m), "") << "IQUAD " << iquad;
    }
}

// The exact quadruplets run on the device, but not where XNL_INIT reads
// beyond its arrays, on one direction or fewer than three frequencies; where
// Q_CHKCONFIG fails, with a spectral tail PWTAIL(1) below 1; nor with set-up,
// which changes the depths between the iterations: the backend runs set-up,
// but doesn't admit the two together.
TEST(Unsupported, RunsTheExactQuadruplets) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.pwtail(1) = 4.F;
    for (const int iquad : {51, 52, 53}) {
        c3.iquad = iquad;
        EXPECT_EQ(unsupported(*m), "") << "IQUAD " << iquad;
    }
    c3.mdc = 1;
    EXPECT_EQ(unsupported(*m), "the exact quadruplets on fewer than 2 directions");
    c3.mdc = 2;
    c3.msc = 2;
    EXPECT_EQ(unsupported(*m), "the exact quadruplets on fewer than 3 frequencies");
    c3.msc = 3;
    EXPECT_EQ(unsupported(*m), "");
    c3.pwtail(1) = 0.9F;
    EXPECT_EQ(unsupported(*m), "the exact quadruplets with a spectral tail PWTAIL(1) below 1");
    c3.pwtail(1) = 1.F;
    EXPECT_EQ(unsupported(*m), "");
    c3.lsetup = 1;
    EXPECT_EQ(unsupported(*m), "the exact quadruplets with wave-induced set-up");
    c3.iquad = 2;
    EXPECT_EQ(unsupported(*m), "");
}

// QUAD 51 and 52 compute at deep water's depth, 2000 m, which XNL_MAIN finds
// below a DEPMIN above it, where a sweep calls it: at a point but the dummy
// one deeper than DEPMIN, in an iteration with the quadruplets.
TEST(UnsupportedExactQuadruplets, NamesDeepWaterBelowTheMinimumDepth) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.itermx = 2;
    c3.depmin = 2500.F;
    // DEP2, whose dummy point's depth XNL_INIT doesn't get.
    const std::vector<float> dep2 = {3000.F, 2400.F, -1.F, 3000.F};
    const std::span<const float> shallow = std::span(dep2).first(3);
    const char* deep =
        "the exact quadruplets of deep water (QUAD 51 and 52) with DEPMIN above 2000 m";
    for (const int iquad : {51, 52}) {
        c3.iquad = iquad;
        EXPECT_EQ(unsupported_exact_quadruplets(*m, dep2), deep) << "IQUAD " << iquad;
        EXPECT_EQ(unsupported_exact_quadruplets(*m, shallow), "") << "IQUAD " << iquad;
    }
    // QUAD 53 computes at the point's depth, which is deeper than DEPMIN.
    c3.iquad = 53;
    EXPECT_EQ(unsupported_exact_quadruplets(*m, dep2), "");
    c3.iquad = 51;
    c3.depmin = 2000.F;
    EXPECT_EQ(unsupported_exact_quadruplets(*m, dep2), "");
    // A stationary computation of one iteration with GEN3's wind input runs it
    // with GEN2's, without the quadruplets.
    c3.depmin = 2500.F;
    c3.itermx = 1;
    c3.iwind = 3;
    EXPECT_EQ(unsupported_exact_quadruplets(*m, dep2), "");
}

// With fewer than 10 directions, SOLMAT's back substitution of a frequency
// with no direction in the sweep reads and writes the previous frequency's
// bins, which the host and the diagnostic image then solve first
// (solver/solmat.hpp). Neither list refuses it: only the quasi-coherent
// model, which only the diagnostic image runs, gives SOLMAT such a current.
TEST(Unsupported, RunsACurrentWithFewDirectionsForSolmat) {
    const auto m = stationary();
    m->swcomm3.icur = 1;
    for (const int mdc : {3, 4, 5, 8, 9, 10}) {
        m->swcomm3.mdc = mdc;
        EXPECT_EQ(unsupported(*m), "") << "MDC " << mdc;
        EXPECT_EQ(diagnostic_unsupported(*m), "") << "MDC " << mdc;
    }
}

// S&L runs on a device in nonstationary computations, but not in stationary
// ones, nor on a grid that repeats in x with fewer than 3 meshes, both errors
// that ERRCHK reports.
TEST(Unsupported, RunsSandlInNonstationaryComputations) {
    const auto m = stationary();
    m->swcomm4.propsc = 3;
    m->swcomm3.nstatc = 1;
    m->swcomm3.mxc = 2;
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm4.kreptx = 1;
    EXPECT_EQ(unsupported(*m), "the S&L scheme on a repeating grid of fewer than 3 meshes");
    m->swcomm3.mxc = 3;
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.nstatc = 0;
    EXPECT_EQ(unsupported(*m), "the S&L scheme in a stationary computation");
}

// SWSIP writes to PRINT as it solves, at OUTP above 0, where it runs: with
// refraction or a frequency shift, for a current or a changing depth, and
// SIGIMPL (PNUMS(8) 1).
TEST(Unsupported, NamesTheOutputOfSip) {
    const auto m = stationary();
    const std::string sip = "the output of SIGIMPL's solver (OUTP above 0)";
    m->swcomm3.icur = 1;
    m->swcomm3.irefr = 1;
    m->swcomm3.pnums(8) = 1.F;
    EXPECT_EQ(sweep_output(*m), "");
    m->swcomm3.pnums(13) = 2.F;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(sweep_output(*m), sip);
    m->swcomm3.icur = 0;
    EXPECT_EQ(sweep_output(*m), "");
    m->swcomm2.dyndep = true;
    EXPECT_EQ(sweep_output(*m), sip);
    m->swcomm3.irefr = 0;
    EXPECT_EQ(sweep_output(*m), "");
    m->swcomm3.itfre = 1;
    EXPECT_EQ(sweep_output(*m), sip);
}

// Below -1, the dummy grid point's depth, SORDUP's and S&L's stencils keep
// exception points, whose action density the CUDA backend clears, and whose
// stopping criteria it counts, in SWAN's order.
TEST(Unsupported, RunsSordupAndSandlBelowTheDummyPointsDepth) {
    const auto m = stationary();
    Arrays arrays(*m);
    m->swcomm3.depmin = -2.F;
    for (const int propsc : {1, 2, 3}) {
        m->swcomm4.propsc = propsc;
        m->swcomm3.nstatc = propsc == 3 ? 1 : 0;
        EXPECT_EQ(unsupported(*m, arrays.computation()), "") << "PROPSC " << propsc;
    }
}

// Across a repeating grid's seam, SWAN reads the dummy point's action
// density before its first exception point clears it, which only SwanIEM
// leaves other than +0.
TEST(Unsupported, NamesActionDensityAtTheDummyPointOnARepeatingGrid) {
    const auto m = stationary();
    Arrays arrays(*m);
    m->swcomm4.propsc = 2;
    m->swcomm4.kreptx = 1;
    m->swcomm3.depmin = -2.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    arrays.ac2[5] = -0.F;
    const std::string reason =
        "SORDUP or S&L with DEPMIN below -1 on a repeating grid, with action density at the "
        "dummy grid point";
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    m->swcomm4.propsc = 3;
    m->swcomm3.nstatc = 1;
    m->swcomm3.mxc = 4;
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    m->swcomm4.propsc = 1;
    m->swcomm3.nstatc = 0;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    m->swcomm4.propsc = 2;
    m->swcomm3.depmin = -1.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    m->swcomm3.depmin = -2.F;
    m->swcomm4.kreptx = 0;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    // Another point's action density.
    m->swcomm4.kreptx = 1;
    arrays.ac2[5] = 0.F;
    arrays.ac2[static_cast<std::size_t>(36 * 34) + 5] = 1.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
}

// SWGEOM leaves the cosine of latitude at an exception point as an earlier
// point set it, so a device's can differ, and its sign shows where the terms
// it multiplies are zeros.
TEST(Unsupported, NamesANegativeCosineOfLatitudeBelowTheDummyPointsDepth) {
    const auto m = stationary();
    Arrays arrays(*m);
    m->swcomm4.propsc = 2;
    m->swcomm4.kspher = 1;
    m->swcomm3.depmin = -2.F;
    m->swcomm3.degrad = 0.017453292F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    const std::string reason =
        "SORDUP or S&L with DEPMIN below -1 in spherical coordinates, with a negative or "
        "non-finite cosine of latitude";
    // At the pole, whose cosine in single precision is about -4.4E-8.
    arrays.ycgrid[7] = 90.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    // SWGEOM makes none at an exception point.
    arrays.kgrpnt[7] = 1;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    arrays.kgrpnt[7] = 9;
    arrays.ycgrid[7] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    // A grid offset past the pole.
    arrays.ycgrid[7] = 52.F;
    m->swcomm2.yoffs = 40.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    m->swcomm2.yoffs = 0.F;
    // A cosine from an earlier computation.
    m->swcomm3.coslat(4) = -0.5F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    m->swcomm3.depmin = -1.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
}

// SORDUP's stencil wraps its second neighbour once across a repeating grid's
// seam, so with fewer than 2 meshes SWOMPU reads outside KGRPNT, an error that
// ERRCHK reports.
TEST(Unsupported, NamesSordupOnARepeatingGridOfFewerThanTwoMeshes) {
    const auto m = stationary();
    m->swcomm4.propsc = 2;
    m->swcomm4.kreptx = 1;
    m->swcomm3.mxc = 1;
    EXPECT_EQ(unsupported(*m), "the SORDUP scheme on a repeating grid of fewer than 2 meshes");
    m->swcomm3.mxc = 2;
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.mxc = 1;
    m->swcomm4.kreptx = 0;
    EXPECT_EQ(unsupported(*m), "");
}

// KSCIP1's wave numbers are NaN at a wet point of depth 0 or less, and a
// device's NaNs don't have the host's bits. The dummy point's own depth, -1,
// doesn't count.
TEST(Unsupported, NamesWetPointsOfNonPositiveDepth) {
    const auto m = stationary();
    Arrays arrays(*m);
    m->swcomm3.depmin = -2.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    const std::string reason = "wet grid points of non-positive depth";
    arrays.depth(9) = 0.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    arrays.depth(9) = -1.5F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), reason);
    // Dry.
    arrays.depth(9) = -2.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    arrays.depth(9) = 0.F;
    m->swcomm3.depmin = 0.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    // At an exception point.
    m->swcomm3.depmin = -2.F;
    arrays.kgrpnt[7] = 1;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
}

// SSURF reads BKD's mean frequency from SIGM_WAM, which SINTGRL sets only
// where EDRKTOT is positive, so at a point with negative action densities it
// reads an earlier point's, another one on a device than in SWAN.
TEST(Unsupported, NamesBkdWithNegativeActionDensities) {
    const auto m = stationary();
    Arrays arrays(*m);
    auto& c3 = m->swcomm3;
    c3.isurf = 6;
    c3.brescl = true;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    const std::string negative =
        "BKD breaking with negative action densities, from a hotstart or a boundary spectrum";
    arrays.ac2.back() = -1.E-6F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), negative);
    arrays.ac2.back() = -0.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    arrays.ac2.front() = -1.E-6F;
    EXPECT_EQ(unsupported(*m, arrays.computation()), negative);
    // Another breaking formulation.
    c3.isurf = 1;
    EXPECT_EQ(unsupported(*m, arrays.computation()), "");
    // Without rescaling, the solver makes negative action densities too.
    c3.isurf = 6;
    c3.brescl = false;
    arrays.ac2.front() = 0.F;
    EXPECT_EQ(unsupported(*m, arrays.computation()),
              "BKD breaking without rescaling negative action densities");
}

// The wind input and drag of the third-generation models run on the device,
// linear growth included.
TEST(Unsupported, RunsTheThirdGenerationWindInputAndDrag) {
    const auto m = stationary();
    for (const int iwind : {3, 4, 5}) {
        m->swcomm3.iwind = iwind;
        m->swcomm3.pwind(31) = 0.0015F;
        for (const int idrag : {1, 2, 3, 4, 5, 6}) {
            m->swcomm3.idrag = idrag;
            EXPECT_EQ(unsupported(*m), "") << "IWIND " << iwind << ", IDRAG " << idrag;
        }
    }
}

// Hersbach and Janssen's limiter, which SWOMPU applies with JANSSEN's wind
// input in a nonstationary run, and the flux limiter in directional space
// run on the device.
TEST(Unsupported, RunsTheLimitersOfHersbachAndJanssenAndOfTheFluxInDirection) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.iwind = 4;
    c3.pnums(20) = 0.1F;
    c3.nstatc = 1;
    EXPECT_EQ(unsupported(*m), "");
    c3.irefr = 1;
    m->swcomm4.propfl = 1;
    EXPECT_EQ(unsupported(*m), "");
}

// The biphase of Eldeberky, Saprykina and De Wit runs on the device; the
// backend averages De Wit's over the grid on the host between the sweeps.
TEST(Unsupported, RunsTheBiphaseOfEveryFormulation) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.itriad = 3;
    for (const int ibiph : {1, 2, 3}) {
        c3.ibiph = ibiph;
        EXPECT_EQ(unsupported(*m), "") << "IBIPH " << ibiph;
    }
}

// A run on msc frequencies from 0.04 Hz with ratio 1 + frintf, as SWAN's
// frequency grid.
std::unique_ptr<model::Modules> frequencies(int msc, float frintf) {
    auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.msc = msc;
    c3.frintf = frintf;
    m->m_genarr.spcsig.allocate({msc});
    float sigma = 2.F * 3.14159265F * 0.04F;
    for (int is = 1; is <= msc; ++is) {
        m->m_genarr.spcsig(is) = sigma;
        sigma = sigma * (1.F + frintf);
    }
    return m;
}

// A run with multiple DIA on mdc directions ddir apart and 34 frequencies,
// with the lambdas of the physics corpus.
std::unique_ptr<model::Modules> multiple_dia(int mdc, float ddir) {
    auto m = frequencies(34, 0.1F);
    auto& c3 = m->swcomm3;
    c3.mdc = mdc;
    c3.ddir = ddir;
    c3.grav = 9.81F;
    c3.pi = 3.14159265F;
    c3.iquad = 4;
    auto& snl4 = m->m_snl4;
    snl4.mdia = 2;
    snl4.lambda.allocate({2});
    snl4.lambda(1) = 0.22F;
    snl4.lambda(2) = 0.32F;
    return m;
}

// SOURCE's loop over the lambdas of MDIA runs on the device, which loads
// FAC4WW's results for each lambda in place of FAC4WW: unsupported() builds
// them to check them, for the backend to start from.
TEST(Unsupported, RunsMultipleDia) {
    const auto m = multiple_dia(36, 2.F * 3.14159265F / 36.F);
    std::vector<DiaCoefficients> dia;
    EXPECT_EQ(unsupported(*m, dia), "");
    EXPECT_EQ(dia.size(), 2U);
}

// The mesh image holds MDIA's sets too.
TEST(Unsupported, RunsMultipleDiaOnAMesh) {
    const auto m = multiple_dia(36, 2.F * 3.14159265F / 36.F);
    m->swcomm2.optg = 5;
    std::vector<DiaCoefficients> dia;
    EXPECT_EQ(unsupported(*m, dia), "");
    EXPECT_EQ(dia.size(), 2U);
}

// SWSNL4 reads AC2 outside its directions where an interaction reaches more
// than MDC directions away, but with a single direction, which MOD wraps
// every direction to. On directions 0.1 apart, lambda 0.32's reach 9.
TEST(Unsupported, NamesMultipleDiaThatReadsOutsideTheDirections) {
    const auto m = multiple_dia(9, 0.1F);
    std::vector<DiaCoefficients> dia;
    EXPECT_EQ(unsupported(*m, dia), "");
    ASSERT_EQ(dia.size(), 2U);
    EXPECT_EQ(std::max(dia[1].wwint(4), dia[1].wwint(2)), 9);
    m->swcomm3.mdc = 8;
    EXPECT_EQ(unsupported(*m),
              "multiple DIA (QUAD 4) with a lambda whose interactions reach more than MDC "
              "directions away, where SWSNL4 reads outside AC2");
    m->swcomm3.mdc = 1;
    EXPECT_EQ(unsupported(*m), "");
}

// FAC4WW's formulas are undefined for a lambda past 0.5, where the argument
// of its ACOS passes -1, and for frequencies whose ratio XIS is 1, whose
// logarithm it divides by; and FAC4WW's XIS reads SPCSIG(0) with fewer than
// 4 frequencies.
TEST(Unsupported, NamesMultipleDiaOutsideTheDomainOfFac4ww) {
    const auto m = multiple_dia(36, 2.F * 3.14159265F / 36.F);
    const std::string domain =
        "multiple DIA (QUAD 4) with a lambda outside the domain of FAC4WW's formulas on these "
        "frequencies and directions";
    auto& lambda = m->m_snl4.lambda;
    lambda(2) = 0.5F;
    EXPECT_EQ(unsupported(*m), "");
    lambda(2) = std::nextafter(0.5F, 1.F);
    EXPECT_EQ(unsupported(*m), domain);
    lambda(2) = 0.32F;
    // XIS is SPCSIG(MSC/2) over the frequency below.
    auto& spcsig = m->m_genarr.spcsig;
    const float sigma = spcsig(17);
    spcsig(17) = spcsig(16);
    EXPECT_EQ(unsupported(*m), domain);
    spcsig(17) = sigma;
    m->swcomm3.msc = 3;
    EXPECT_EQ(unsupported(*m),
              "multiple DIA (QUAD 4) with fewer than 4 frequencies, where FAC4WW reads outside "
              "SPCSIG");
    m->swcomm3.msc = 4;
    EXPECT_EQ(unsupported(*m), "");
}

// SWSNL4 reads SA1 and SA2 below MSC4MI where the frequencies above that a
// lambda's interactions reach, ISP1, are more than those below, -ISM1: at
// lambda 0.00009997 on frequencies 1.0001 apart, whose ratio 1 + lambda
// rounds to, ISP1 is 2 and ISM1 -1.
TEST(Unsupported, NamesMultipleDiaThatReadsOutsideTheFrequencies) {
    const auto m = multiple_dia(36, 2.F * 3.14159265F / 36.F);
    m->swcomm3.msc = 4;
    auto& spcsig = m->m_genarr.spcsig;
    spcsig(1) = 1.F;
    spcsig(2) = 1.0001F;
    spcsig(3) = 1.0002F;
    spcsig(4) = 1.0003F;
    m->m_snl4.mdia = 1;
    m->m_snl4.lambda(1) = 0.00009997F;
    EXPECT_EQ(unsupported(*m),
              "multiple DIA (QUAD 4) with a lambda for which SWSNL4 reads its work arrays "
              "outside their frequencies");
}

// FAC4WW writes lines of TRACE, and of TEST from level 40, which a device
// that loads its results can't, whatever runs TRACE and TEST: refused, where
// other TEST levels and TRACE are only the sweep's output, which the split
// sweep or the serial mode may run.
TEST(Unsupported, NamesMultipleDiaWithTheTraceAndTestOfFac4ww) {
    const auto m = multiple_dia(36, 2.F * 3.14159265F / 36.F);
    auto& o4 = m->ocpcomm4;
    const std::string fac4ww =
        "multiple DIA (QUAD 4) with TRACE or TEST level 40 and above, at which FAC4WW writes";
    o4.itrace = 1;
    EXPECT_EQ(unsupported(*m), fac4ww);
    o4.itrace = 0;
    o4.itest = 40;
    EXPECT_EQ(unsupported(*m), fac4ww);
    o4.itest = 39;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(sweep_output(*m), "TEST level 39 (the GPU runs levels below 10)");
    m->swcomm3.iquad = 2;
    o4.itest = 40;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(sweep_output(*m), "TEST level 40 (the GPU runs levels below 10)");
    o4.itest = 0;
    o4.itrace = 1;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(sweep_output(*m), "TRACE");
}

// The same with ST6's wind input.
std::unique_ptr<model::Modules> st6(int msc, float frintf) {
    auto m = frequencies(msc, frintf);
    m->swcomm3.iwind = 8;
    return m;
}

// CALC_LFACTOR extends the frequencies to the first above 10 Hz into
// RDFSIN(100), which SWAN leaves undefined where none of 100 more gets there
// or where that takes more than 100.
TEST(Unsupported, RunsSt6WhereCalcLfactorStaysWithinRdfsin) {
    const auto ok = st6(34, 0.1F);
    EXPECT_EQ(lfactor_frequencies(*ok), 59);
    EXPECT_EQ(unsupported(*ok), "");

    const auto fine = st6(34, 0.001F);
    EXPECT_EQ(lfactor_frequencies(*fine), -99);
    EXPECT_EQ(unsupported(*fine),
              "ST6 or BABANIN wind input on a frequency grid that 100 more frequencies do not "
              "extend to 10 Hz");

    const auto many = st6(90, 0.03F);
    EXPECT_GT(lfactor_frequencies(*many), 100);
    EXPECT_EQ(unsupported(*many),
              "ST6 or BABANIN wind input on a frequency grid that, extended to 10 Hz, has more "
              "than 100 frequencies");
}

// Frequency-dependent breaking runs on the device, but where SWANINTGRATSPC
// writes an error: up to beyond the highest frequency, for a moment of power
// 0 or POWER whose tail does not converge, at least PWTAIL(1) - 1.
TEST(Unsupported, RunsFrequencyDependentBreakingWhereItsMomentsConverge) {
    const auto m = frequencies(34, 0.1F);
    auto& c3 = m->swcomm3;
    c3.isurf = 1;
    c3.ifrsrf = 1;
    c3.pi2 = 2.F * 3.14159265F;
    c3.pwtail(1) = 4.F;
    c3.psurf(16) = 2.F;
    c3.psurf(18) = 1000.F;
    EXPECT_EQ(unsupported(*m), "");
    const std::string error =
        "frequency-dependent breaking with FMAX above the highest frequency and a moment's power "
        "(0 or POWER) at least PWTAIL(1) - 1, for which SWAN writes an error";
    c3.psurf(16) = 3.F;
    EXPECT_EQ(unsupported(*m), error);
    c3.psurf(18) = 0.5F;
    EXPECT_EQ(unsupported(*m), "");
    c3.psurf(18) = 1000.F;
    c3.psurf(16) = -1.F;
    c3.pwtail(1) = 1.F;
    EXPECT_EQ(unsupported(*m), error);
}

// ST6's whitecapping, and its swell dissipation of Rogers, Ardhuin or
// Zieger, run on the device.
TEST(Unsupported, RunsTheWhitecappingAndSwellDissipationOfSt6) {
    const auto m = st6(34, 0.1F);
    auto& c3 = m->swcomm3;
    c3.iwcap = 8;
    for (const int swell : {1, 2, 3}) {
        c3.rogers = swell == 1;
        c3.ardhuin = swell == 2;
        c3.zieger = swell == 3;
        EXPECT_EQ(unsupported(*m), "") << "swell dissipation " << swell;
    }
}

// SOLMT1 reads the blocked bins that only SIGEXPL's STRSSB marks, with a
// frequency shift. Otherwise they stay false, as a computation's LSWMAT
// starts on both backends, so every explicit scheme runs.
TEST(Unsupported, RunsTheExplicitSchemesInFrequencySpace) {
    const auto m = stationary();
    m->swcomm3.icur = 1;
    for (const float scheme : {2.F, 3.F}) {
        for (const int itfre : {0, 1}) {
            m->swcomm3.pnums(8) = scheme;
            m->swcomm3.itfre = itfre;
            EXPECT_EQ(unsupported(*m), "") << "PNUMS(8) " << scheme << ", ITFRE " << itfre;
        }
    }
}

// SWBRAGG1 reads FBDXY, and SWFB FB, at every point, and SWFB interpolates
// between neighbouring wave numbers.
TEST(Unsupported, RunsBraggScatteringOnTheBottomSpectraOfEveryPoint) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    auto& bragg = m->swanbraggscat;
    c3.mcgrd = 5;
    c3.ibrag = 1;
    EXPECT_EQ(unsupported(*m), "Bragg scattering without the bottom spectra of every point");
    bragg.fbdxy.allocate({c3.mdc, c3.mdc, c3.msc, c3.mcgrd});
    EXPECT_EQ(unsupported(*m), "");
    const char* small =
        "Bragg scattering without a bottom spectrum of at least 2 by 2 wave numbers at every "
        "point";
    c3.ibrag = 3;
    bragg.mkbx = 2;
    bragg.mkby = 2;
    EXPECT_EQ(unsupported(*m), small);
    bragg.fb.allocate({2, 2, c3.mcgrd});
    EXPECT_EQ(unsupported(*m), "");
    bragg.mkby = 1;
    bragg.fb.deallocate();
    bragg.fb.allocate({2, 1, c3.mcgrd});
    EXPECT_EQ(unsupported(*m), small);
}

TEST(Unsupported, RunsTheDissipationOfTheEnvironment) {
    const auto m = stationary();
    m->swcomm3.imud = 1;
    m->swcomm3.iveg = 2;
    m->swcomm3.ilmax = 1;
    m->swcomm3.iturbv = 1;
    m->swcomm3.iice = 6;
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.iveg = 3;
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.ilmax = 0;
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.iveg = 2;
    EXPECT_EQ(unsupported(*m), "vegetation of IVEG 1 or 2 without layers");
    m->swcomm3.iveg = 1;
    EXPECT_EQ(unsupported(*m), "vegetation of IVEG 1 or 2 without layers");
}

// No obstacle stops the CUDA backend. After surf beat's first COMPUTE, an
// obstacle reflects SwanIEM's EBIG, which a device holds for the sweep; and
// SWTRCF writes to PRINT at every point beside a dam of d'Angremond and Van
// der Meer, which the split sweep runs (sweep_output).
TEST(Unsupported, RunsEveryObstacle) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.numobs = 2;
    auto& obstacles = m->m_obsta.fobstac;
    obstacles.resize(2);
    obstacles[0].trtype = 1;
    obstacles[1].trtype = 12;
    obstacles[1].rftyp1 = 1;
    c3.lsrfb = true;
    m->swaniem.ntf = 5;
    EXPECT_EQ(unsupported(*m), "");
    obstacles[1].trtype = 2;
    EXPECT_EQ(unsupported(*m), "");
}

// The quasi-coherent model's scattering runs on the device, by depth or
// current, as does GEN4 without breaking.
TEST(Unsupported, RunsQcScattering) {
    const auto m = scattering();
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.icur = 1;
    m->swcomm3.iqcm = 2;
    input_grid(*m, 2, 24, 16, m->m_genarr.uxb);
    input_grid(*m, 3, 24, 16, m->m_genarr.uyb);
    EXPECT_EQ(unsupported(*m), "");
    m->swcomm3.igen = 4;
    EXPECT_EQ(unsupported(*m), "");
    // A regular input grid of one row.
    m->swcomm2.myg(2) = 1;
    m->swcomm2.dyg(2) = 0.F;
    EXPECT_EQ(unsupported(*m), "");
}

// SWQCSURF and SWCOLLECT, QC surf breaking's, run on the host only; and
// SWMAIN sets the quasi-coherent model up only with QC scattering. SWCOMP's
// hook refuses both before it sets up the plans of the breaking's
// transforms, which have no sizes without SWQCINIT.
TEST(Unsupported, NamesQcSurfBreakingAndGen4WithoutScattering) {
    const auto m = scattering();
    m->swcomm3.igen = 4;
    EXPECT_EQ(unsupported_quasi_coherent(*m, true), "");
    m->swcomm3.isurf = 1;
    const std::string breaking = "the quasi-coherent model's surf breaking (GEN4 with BREAKING)";
    EXPECT_EQ(unsupported(*m), breaking);
    EXPECT_EQ(unsupported_quasi_coherent(*m, true), breaking);
    m->swcomm3.iqcm = 0;
    EXPECT_EQ(unsupported(*m), breaking);
    EXPECT_EQ(unsupported_quasi_coherent(*m, true), breaking);
    m->swcomm3.isurf = 0;
    EXPECT_EQ(unsupported(*m), "GEN4 without QC scattering (SCAT)");
    EXPECT_EQ(unsupported_quasi_coherent(*m, true), "GEN4 without QC scattering (SCAT)");
}

// Set-up changes DEP2 between the iterations, which the quasi-coherent model
// reads, so the backend, which runs set-up, doesn't admit the two together.
TEST(Unsupported, NamesQcWithSetup) {
    const auto m = scattering();
    m->swcomm3.lsetup = 1;
    EXPECT_EQ(unsupported(*m), "the quasi-coherent model with wave-induced set-up");
    m->swcomm3.iqcm = 0;
    EXPECT_EQ(unsupported(*m), "");
}

// The input fields SVALQI interpolates over the coherent region, where its
// reads would leave the field or reach code only the host runs.
TEST(Unsupported, NamesQcInputFieldsSvalqiCannotRead) {
    const auto with = [](auto&& change) {
        const auto m = scattering();
        m->swcomm3.icur = 1;
        m->swcomm2.varwlv = true;
        input_grid(*m, 7, 24, 16, m->m_genarr.wlevl);
        input_grid(*m, 2, 24, 16, m->m_genarr.uxb);
        input_grid(*m, 3, 24, 16, m->m_genarr.uyb);
        change(*m);
        return unsupported(*m);
    };
    EXPECT_EQ(with([](model::Modules&) {}), "");
    const std::string small = "the quasi-coherent model with an input field smaller than its grid";
    EXPECT_EQ(with([](model::Modules& m) { m.swcomm2.mxg(1) = 25; }), small);
    EXPECT_EQ(with([](model::Modules& m) { m.swcomm2.myg(7) = 17; }), small);
    EXPECT_EQ(with([](model::Modules& m) { m.m_genarr.uyb.deallocate(); }), small);
    // Without VARWLV, SWQCDFT reads no water level; with IQCM 2, no bottom.
    EXPECT_EQ(with([](model::Modules& m) {
                  m.swcomm2.varwlv = false;
                  m.m_genarr.wlevl.deallocate();
              }),
              "");
    EXPECT_EQ(with([](model::Modules& m) {
                  m.swcomm3.iqcm = 2;
                  m.swcomm2.dxg(1) = 0.F;
              }),
              "");
    EXPECT_EQ(with([](model::Modules& m) { m.swcomm2.igtype(2) = 3; }),
              "the quasi-coherent model with an unstructured input grid");
    EXPECT_EQ(with([](model::Modules& m) {
                  m.swcomm2.igtype(3) = 2;
                  m.swcomm2.stagx(3) = 0.5F;
              }),
              "the quasi-coherent model with a staggered curvilinear input grid");
    // Without stagger, SVALQI reads a curvilinear grid at the point's own
    // index, up to MXCGL + (MYCGL - 1) MXG.
    EXPECT_EQ(with([](model::Modules& m) {
                  m.swcomm2.igtype(1) = 2;
                  m.swcomm2.stagx(1) = 0.009F;
              }),
              "");
    EXPECT_EQ(with([](model::Modules& m) {
                  m.swcomm2.igtype(1) = 2;
                  m.m_parall.mxcgl = 25;
              }),
              "the quasi-coherent model with a curvilinear input grid smaller than the "
              "computational grid");
    const std::string regular =
        "the quasi-coherent model with a regular input grid of one point "
        "in x or a spacing that is zero or not finite";
    EXPECT_EQ(with([](model::Modules& m) {
                  m.swcomm2.mxg(7) = 1;
                  m.swcomm2.myg(7) = 16;
              }),
              regular);
    EXPECT_EQ(with([](model::Modules& m) { m.swcomm2.dxg(2) = 0.F; }), regular);
    EXPECT_EQ(
        with([](model::Modules& m) { m.swcomm2.dyg(3) = std::numeric_limits<float>::infinity(); }),
        regular);
}

// SWQCSCAT reads two frequencies around each wave number, and turns the
// spectrum's wave numbers into indices of its grid by the grid's spacings.
TEST(Unsupported, NamesQcGridsSwqcscatCannotUse) {
    auto m = scattering();
    m->swcomm3.msc = 1;
    EXPECT_EQ(unsupported(*m), "the quasi-coherent model with fewer than two frequencies");
    // The Wigner distribution of one direction reads direction 0.
    m = scattering();
    m->swcomm3.mdc = 1;
    EXPECT_EQ(unsupported(*m), "the quasi-coherent model with fewer than two directions");
    const std::string resolution =
        "the quasi-coherent model with a directional or frequency "
        "resolution that is zero or not finite";
    m = scattering();
    m->swcomm3.ddir = 0.F;
    EXPECT_EQ(unsupported(*m), resolution);
    m = scattering();
    m->swcomm3.frintf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(unsupported(*m), resolution);
    m = scattering();
    m->swanqcm.mkyc = 1;
    EXPECT_EQ(unsupported(*m),
              "a wave number grid of the quasi-coherent model with fewer than two points");
    m = scattering();
    m->swanqcm.kx(25) = m->swanqcm.kx(1);
    EXPECT_EQ(unsupported(*m),
              "a wave number grid of the quasi-coherent model whose spacing is zero or not "
              "finite");
    m = scattering();
    m->swanqcm.ky(1) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(unsupported(*m),
              "a wave number grid of the quasi-coherent model whose spacing is zero or not "
              "finite");
}

// FFTPACK's requirement of the plan of the coherent region's transforms,
// which CFFT2I sets up before the backend starts, and which CFFT2F, which
// traps on a device, reads: SWQCINIT's single-precision logarithm gives
// FFTPACK's double-precision one but at NCOZ 8192, where its LENSAV is 2
// short.
TEST(Unsupported, NamesQcTransformsFftpackRefuses) {
    for (const int ncoz : {2, 4, 8, 12, 16, 24, 4096}) {
        EXPECT_EQ(unsupported_quasi_coherent(*scattering(ncoz), true), "") << "NCOZ " << ncoz;
    }
    const auto m = scattering(8192);
    EXPECT_EQ(m->swanqcm.lensav, 32800);
    EXPECT_EQ(unsupported_quasi_coherent(*m, true),
              "a coherent region of the quasi-coherent model whose transforms FFTPACK refuses");
}

// A second computation would run SWQCINIT again, which grows MKXC and MKYC
// and writes KX and KY beyond their arrays, as SWAN does.
TEST(Unsupported, NamesASecondComputationWithQc) {
    model::Modules m{};
    // MKXC and MKYC as SWINIT leaves them (swanmain.ftn:1689-1690), for
    // SWQCINIT to compute.
    m.swanqcm.mkxc = -1;
    m.swanqcm.mkyc = -1;
    EXPECT_EQ(unsupported_quasi_coherent(m, false), "");
    m.swanqcm.kx.allocate({25});
    m.swanqcm.ky.allocate({25});
    EXPECT_EQ(unsupported_quasi_coherent(m, false),
              "a second computation with the quasi-coherent model");
}

// SWQCINIT computes MKXC and MKYC where both are left out (-1), and takes
// them as given otherwise: one left out, or either below 1, makes it allocate
// a grid of no point, or fewer, and write its first.
TEST(Unsupported, NamesAWaveNumberGridSwqcinitCannotSize) {
    model::Modules m{};
    const std::string pair =
        "a wave number grid of the quasi-coherent model with only one of "
        "MKXC and MKYC, or either below 1";
    for (const auto& [mkxc, mkyc, refused] :
         {std::tuple{-1, -1, false}, std::tuple{24, 24, false}, std::tuple{1, 1, false},
          std::tuple{24, -1, true}, std::tuple{-1, 24, true}, std::tuple{0, 24, true},
          std::tuple{24, -2, true}}) {
        m.swanqcm.mkxc = mkxc;
        m.swanqcm.mkyc = mkyc;
        EXPECT_EQ(unsupported_quasi_coherent(m, false), refused ? pair : "")
            << "MKXC " << mkxc << ", MKYC " << mkyc;
    }
}

// SWQCINIT's sizes of the transforms' work arrays, in int, must not have
// overflowed.
TEST(Unsupported, NamesQcSizesBeyondSwansIntegers) {
    EXPECT_EQ(unsupported_quasi_coherent(*scattering(), true), "");
    // NCOZ squared, 2147580964, is beyond INT_MAX, and wraps.
    constexpr int ncoz = 46342;
    const auto m = scattering(ncoz);
    EXPECT_EQ(m->swanqcm.lenwft,
              static_cast<int>(2U * static_cast<unsigned>(ncoz) * static_cast<unsigned>(ncoz)));
    EXPECT_EQ(unsupported_quasi_coherent(*m, true),
              "the quasi-coherent model with sizes beyond SWAN's integers");
}

// The coherent zones of the 12 points of a 4 by 3 grid of 50 m cells, each of
// 4 by 4 samples 10 m apart from 20 m before the point, on a bottom 5 m deep
// at 8 by 8 nodes 50 m apart from (-100, -100), where DEP2 is 5 m.
struct Zones {
    std::unique_ptr<model::Modules> m = scattering(4);
    std::vector<float> dep2 = std::vector<float>(13, 5.F);

    // The bottom's node (ix, iy), node (4, 4) at the point (50, 50).
    [[nodiscard]] float& node(int ix, int iy) const {
        return m->m_genarr.depth(ix + (8 * (iy - 1)));
    }
    [[nodiscard]] std::string refused() const { return unsupported_coherent_zones(*m, dep2); }
};

Zones zones() {
    Zones z;
    auto& c2 = z.m->swcomm2;
    auto& c3 = z.m->swcomm3;
    auto& g = z.m->m_genarr;
    c3.mxc = 4;
    c3.myc = 3;
    c3.mcgrd = 13;
    c3.depmin = 0.05F;
    g.xcgrid.allocate({4, 3});
    g.ycgrid.allocate({4, 3});
    g.kgrpnt.allocate({4, 3});
    for (int iy = 1; iy <= 3; ++iy) {
        for (int ix = 1; ix <= 4; ++ix) {
            g.xcgrid(ix, iy) = 50.F * static_cast<float>(ix - 1);
            g.ycgrid(ix, iy) = 50.F * static_cast<float>(iy - 1);
            g.kgrpnt(ix, iy) = 1 + ix + (4 * (iy - 1));
        }
    }
    for (const int igrid : {1, 2, 3}) {
        input_grid(*z.m, igrid, 8, 8, igrid == 1 ? g.depth : (igrid == 2 ? g.uxb : g.uyb));
        c2.xpg(igrid) = -100.F;
        c2.ypg(igrid) = -100.F;
        c2.cospg(igrid) = 1.F;
        c2.sinpg(igrid) = 0.F;
        c2.excfld(igrid) = -99.F;
    }
    auto& q = z.m->swanqcm;
    q.xpsc.allocate({4});
    for (int i = 1; i <= 4; ++i) {
        q.xpsc(i) = -20.F + (10.F * static_cast<float>(i - 1));
    }
    return z;
}

// SWQCDFT makes NaNs of a coherent zone that it transforms with a sample no
// deeper than 0, whose bits a device doesn't reproduce: the backend refuses
// where a wet point's zone reaches one, unless SWQCDFT skips the zone as flat.
TEST(Unsupported, NamesCoherentZonesReachingDryLand) {
    const std::string dry =
        "the quasi-coherent model with a coherent zone that reaches a depth of 0 or less";
    Zones z = zones();
    EXPECT_EQ(z.refused(), "");
    z.node(4, 4) = 0.F;
    EXPECT_EQ(z.refused(), dry);
    // The constant water level counts, as SWQCDFT adds it.
    z.node(4, 4) = 0.5F;
    EXPECT_EQ(z.refused(), "");
    z.m->swcomm3.wlev = -0.5F;
    EXPECT_EQ(z.refused(), dry);
    z.m->swcomm3.wlev = 0.F;
    // The bottom's exception value is no depth.
    z.node(4, 4) = -99.F;
    EXPECT_EQ(z.refused(), "");
    // Nor do points no deeper than DEPMIN, where SWQCDFT doesn't run.
    z.node(4, 4) = 0.F;
    std::fill(z.dep2.begin(), z.dep2.end(), 0.05F);
    EXPECT_EQ(z.refused(), "");
    // A bottom 0 m deep everywhere: every zone is flat, which SWQCDFT
    // skips; and one node of it 1 m higher.
    z = zones();
    z.m->m_genarr.depth.fill(0.F);
    EXPECT_EQ(z.refused(), "");
    z.node(4, 4) = -1.F;
    EXPECT_EQ(z.refused(), dry);
    // By current alone (IQCM 2), SWQCDFT doesn't run.
    z.m->swcomm3.iqcm = 2;
    z.m->swcomm3.icur = 1;
    EXPECT_EQ(z.refused(), "");
}

// The serial mode runs TRACE and TEST, which the scan's SVALQI, a call that
// SWAN doesn't make, must not write: it samples with both off, and leaves
// them as they were.
TEST(Unsupported, ScansCoherentZonesWithoutTraceOrTest) {
    Zones z = zones();
    auto& o4 = z.m->ocpcomm4;
    o4.itrace = 100;
    o4.itest = 300;
    const int entries = swan::detail::svalqi_entries();
    EXPECT_EQ(z.refused(), "");
    EXPECT_EQ(swan::detail::svalqi_entries(), entries);
    EXPECT_EQ(o4.itrace, 100);
    EXPECT_EQ(o4.itest, 300);
}

// SVALQI converts a sample's position on a regular input grid to indices,
// which a position that is not a number would make of a NaN.
TEST(Unsupported, NamesCoherentZonesWithoutPositions) {
    const std::string position =
        "the quasi-coherent model with a coherent zone whose position "
        "on an input grid is not a number";
    Zones z = zones();
    z.m->swcomm2.ypg(1) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(z.refused(), position);
    // The current's grids, by current alone.
    z = zones();
    z.m->swcomm3.iqcm = 2;
    z.m->swcomm3.icur = 1;
    EXPECT_EQ(z.refused(), "");
    z.m->swcomm2.cospg(3) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(z.refused(), position);
    // A curvilinear grid, read at the point's own index.
    z.m->swcomm2.igtype(3) = 2;
    EXPECT_EQ(z.refused(), "");
}

// The device's free memory against the bytes the backend's next allocations
// add to what it holds: a buffer that shrinks gives none back to the sum, as
// it may free after another allocates.
TEST(MemoryShortfall, NamesTheBuffersThatGrow) {
    const std::array<Allocation, 3> allocations{Allocation{.name = "AC2", .now = 100, .next = 400},
                                                Allocation{.name = "CFT", .now = 0, .next = 50},
                                                Allocation{.name = "KX", .now = 80, .next = 10}};
    EXPECT_EQ(memory_shortfall(allocations, 350), "");
    EXPECT_EQ(memory_shortfall(allocations, 349),
              "350 more bytes of GPU memory (AC2 300, CFT 50) than the 349 free");
    const std::array<Allocation, 2> huge{
        Allocation{.name = "A", .next = std::numeric_limits<std::size_t>::max()},
        Allocation{.name = "B", .next = 2}};
    EXPECT_EQ(memory_shortfall(huge, 1000), "more GPU memory than 64 bits count");
}

// The prepare hook's memory check of the exact quadruplets' tables: beyond
// the free memory, its refusal names the files XNL_INIT left, as the hook's
// other refusals after XNL_INIT do; here XNL_INIT's log, in a directory of the
// test's own.
TEST(MemoryShortfall, NamesTheFilesXnlInitLeftWithTheExactQuadruplets) {
    namespace fs = std::filesystem;
    const fs::path start = fs::current_path();
    const fs::path dir = start / "unsupported_test" / "xnl_tables_shortfall";
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::current_path(dir);
    std::ofstream("xnl4v5.log").close();
    const auto m = stationary();
    m->swcomm3.iquad = 51;
    const std::vector<float> depth = {40.F};
    fortran::Io io;
    const std::array<Allocation, 2> growth{
        Allocation{.name = "Q_SIG", .next = 136},
        Allocation{.name = "the exact quadruplets' loci", .now = 400, .next = 1400}};
    EXPECT_EQ(xnl_tables_shortfall(*m, io, depth.data(), 1, growth, 1136), "");
    EXPECT_EQ(xnl_tables_shortfall(*m, io, depth.data(), 1, growth, 1135),
              "it needs 1136 more bytes of GPU memory (Q_SIG 136, the exact quadruplets' loci "
              "1000) than the 1135 free. XNL_INIT has run already: it deleted any earlier "
              "xnl4v5.err and left xnl4v5.log in the working directory");
    fs::current_path(start);
    fs::remove_all(dir);
}

// The diagnostic image runs only the options its own cases verify, which the
// normal image may come to run before it does.
TEST(DiagnosticUnsupported, NamesNothingItsCasesVerify) {
    const auto m = stationary();
    m->swcomm3.ladds = true;
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

TEST(DiagnosticUnsupported, NamesAnUnverifiedOptionAndWhyTheImageRuns) {
    const auto m = stationary();
    m->swcomm3.iquad = 51;
    m->swcomm3.ladds = true;
    const std::string option = "the exact quadruplets (QUAD 51 to 53)";
    EXPECT_EQ(diagnostic_unsupported(*m), option + " with ADDDIS output");
    m->swcomm3.ladds = false;
    EXPECT_EQ(diagnostic_unsupported(*m), option + " in the diagnostic device image");
    m->ocpcomm4.itrace = 1;
    EXPECT_EQ(diagnostic_unsupported(*m), option + " in a computation whose sweeps write");
}

// Both images run the multiple DIA, the diagnostic one with its own copy of
// the lambdas' sets (barracuda_set_dia).
TEST(DiagnosticUnsupported, RunsTheMultipleDia) {
    const auto m = stationary();
    m->swcomm3.iquad = 4;
    m->swcomm3.ladds = true;
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// Both images run diffraction, wave-induced set-up, frequency-dependent
// breaking and every biphase, Saprykina's and De Wit's among them.
TEST(DiagnosticUnsupported, RunsDiffractionSetupFreqdepAndEveryBiphase) {
    const auto m = stationary();
    auto& c3 = m->swcomm3;
    c3.ladds = true;
    c3.idiffr = 1;
    c3.lsetup = 1;
    c3.isurf = 1;
    c3.ifrsrf = 1;
    for (const int ibiph : {1, 2, 3}) {
        c3.ibiph = ibiph;
        EXPECT_EQ(diagnostic_unsupported(*m), "") << "IBIPH " << ibiph;
    }
}

// The mesh diagnostic image runs a mesh's computations of the diagnostic
// image.
TEST(DiagnosticUnsupported, RunsMeshes) {
    const auto m = stationary();
    m->swcomm2.optg = 5;
    m->swcomm3.ladds = true;
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// Both images run slice B's sources: every wind input and drag, with linear
// growth, the whitecapping of Ardhuin, Rogers and Zieger, the triads and
// the quadruplets the normal image runs.
TEST(DiagnosticUnsupported, RunsSliceBsSources) {
    const auto m = stationary();
    m->swcomm3.ladds = true;
    m->swcomm3.iwind = 4;
    m->swcomm3.pwind(31) = 0.0015F;
    m->swcomm3.idrag = 6;
    m->swcomm3.iwcap = 9;
    m->swcomm3.itriad = 1;
    m->swcomm3.iquad = 3;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// Both images run refraction on spherical coordinates (DSPHER).
TEST(DiagnosticUnsupported, RunsRefractionOnSphericalCoordinates) {
    const auto m = stationary();
    m->swcomm3.ladds = true;
    m->swcomm4.kspher = 1;
    m->swcomm3.irefr = 1;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// Both images run the flux limiter in directional space (SWFLXD), which
// fluxlim-leak verifies with ADDDIS's leak.
TEST(DiagnosticUnsupported, RunsTheFluxLimiterInDirectionalSpace) {
    const auto m = stationary();
    m->swcomm3.ladds = true;
    m->swcomm3.irefr = 1;
    m->swcomm4.propfl = 1;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// Both images run slice C's environment: obstacles, SIGEXPL, mud, vegetation,
// turbulence, sea ice and Bragg scattering, the diagnostic one with its own
// copy of the module arrays they read (barracuda_set_sweep_arrays).
TEST(DiagnosticUnsupported, RunsSliceCsEnvironment) {
    const auto m = stationary();
    m->swcomm3.ladds = true;
    m->swcomm3.numobs = 1;
    m->swcomm3.imud = 1;
    m->swcomm3.iturbv = 1;
    m->swcomm3.iice = 3;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(diagnostic_unsupported(*m), "");
    m->swcomm3.icur = 1;
    m->swcomm3.itfre = 1;
    m->swcomm3.pnums(8) = 2.F;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// Both images run S&L in nonstationary computations, the diagnostic one with
// its own CAX1 and CAY1.
TEST(DiagnosticUnsupported, RunsSandl) {
    const auto m = stationary();
    m->swcomm4.propsc = 3;
    m->swcomm3.nstatc = 1;
    m->swcomm3.mxc = 3;
    m->swcomm3.ladds = true;
    EXPECT_EQ(unsupported(*m), "");
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

// The diagnostic image runs the quasi-coherent model's scattering, and GEN4
// with it, which the backend runs in no other image (CudaBackend::start).
TEST(DiagnosticUnsupported, RunsQcScattering) {
    const auto m = scattering();
    EXPECT_EQ(diagnostic_unsupported(*m), "");
    m->swcomm3.igen = 4;
    EXPECT_EQ(diagnostic_unsupported(*m), "");
}

}  // namespace
}  // namespace barracuda::backend::cuda
