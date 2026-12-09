// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCreateEdges, SwanGridTopology (with SwanGridVert, SwanGridCell,
// SwanGridFace and SwanPrintGridInfo) and SwanInitCompGrid (with
// SwanCheckGrid) against the reference: random grids, numbered in order of
// rows or at random, with islands and bays, mirrored so that every cell runs
// clockwise (a left-handed grid), and from each grid generator; and the
// errors: more than 10 faces around a vertex, a cell that runs the other way
// round, interior vertices with fewer than four cells and vertices with more
// than ten, angles over 143 degrees, a grid of acute triangles, cells of no
// area, and the trace. GRIDOBJECT is compared where SWAN sets it
// (meshes.hpp).

#include <gtest/gtest.h>

#include <array>
#include <functional>
#include <string>
#include <utility>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/swancreateedges.hpp"
#include "grid/swangridtopology.hpp"
#include "grid/swaninitcompgrid.hpp"
#include "meshes.hpp"
#include "model/modules.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
void swaninitcompgrid_(int* logcom);
void swangridvert_(const int* nverts, const float* xcugrd, const float* ycugrd, const int* vmark);
void swangridcell_(const int* ncells, const int* nverts, const float* xcugrd, const float* ycugrd,
                   const int* kvertc);
void swangridface_(const int* nfaces, const int* ncells, const int* nverts, const float* xcugrd,
                   const float* ycugrd, const int* kvertf);
}

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

struct Call {
    std::function<void(model::Modules&)> prepare = [](model::Modules&) {};
    std::function<void()> reference;
    std::function<void(model::Modules&, fortran::Io&)> port;
    // Zero what SWAN leaves unset in GRIDOBJECT before comparing.
    bool topology = true;
    // Copy the port's GRIDOBJECT to the reference's before comparing, where
    // the routine stops with it half set.
    bool skip_gridobject = false;
    int itest = 0;
    int itrace = 0;
    // What else differs, compared in the child.
    std::function<std::string()> more = [] { return std::string(); };
};

std::string compare(const std::string& name, const Call& r) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        r.prepare(m);
        // What the reference wrote while preparing went to init/; the sides
        // write to their own directories.
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        m.ocpcomm4.itest = r.itest;
        m.ocpcomm4.itrace = r.itrace;
        m.ocpcomm4.ltrace = r.itrace > 0;
    };
    c.reference = [&] {
        differential::store(m);
        r.reference();
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        r.port(port_after, io);
    };
    c.differences = [&] {
        if (r.skip_gridobject) {
            ref_after.swangridobjects = port_after.swangridobjects;
        } else if (r.topology) {
            meshes::defined_topology(port_after);
            meshes::defined_topology(ref_after);
        }
        return differential::sides::joined(differential::differences(port_after, ref_after)) +
               r.more();
    };
    return differential::sides::compare(name, c);
}

std::function<void(model::Modules&)> grid(const meshes::Mesh& mesh,
                                          int generator = model::SwanGriddata::meth_triangle) {
    return [mesh, generator](model::Modules& m) { meshes::load(m, mesh, generator); };
}

// SwanCreateEdges on the grid.
std::string create_edges(const std::string& name, const meshes::Mesh& mesh) {
    Call r;
    r.prepare = grid(mesh);
    r.reference = [] { swancreateedges_(); };
    r.port = [](model::Modules& m, fortran::Io& io) { swancreateedges(m, io); };
    return compare(name, r);
}

// SwanGridTopology on the grid, with the reference's KVERTF.
std::string topology(const std::string& name, const meshes::Mesh& mesh,
                     int generator = model::SwanGriddata::meth_triangle, int itrace = 0) {
    Call r;
    r.prepare = [mesh, generator](model::Modules& m) {
        meshes::load(m, mesh, generator);
        differential::store(m);
        swancreateedges_();
        differential::load(m);
    };
    r.reference = [] { swangridtopology_(); };
    r.port = [](model::Modules& m, fortran::Io& io) { swangridtopology(m, io); };
    r.itrace = itrace;
    return compare(name, r);
}

const std::array<meshes::Spec, 5> kSpecs{{
    {.nx = 6, .ny = 4, .seed = 1},
    {.nx = 8, .ny = 7, .jitter = 0.35F, .seed = 2, .holes = {{2, 4, 2, 4}, {5, 8, 5, 7}}},
    {.nx = 5, .ny = 6, .spacing = 0.01F, .seed = 3, .shuffled = true},
    {.nx = 7, .ny = 3, .seed = 4, .holes = {{0, 2, 1, 2}}, .mirrored = true},
    {.nx = 3, .ny = 9, .spacing = 2500.F, .jitter = 0.4F, .seed = 5, .shuffled = true},
}};

TEST(SwanCreateEdges, Grids) {
    for (std::size_t k = 0; k < kSpecs.size(); ++k) {
        EXPECT_EQ(create_edges("grid-" + std::to_string(k), meshes::mesh(kSpecs[k])), "") << k;
    }
    EXPECT_EQ(create_edges("fan-10", meshes::fan(10)), "");
    // KVERTF allocated already, with room to spare.
    Call r;
    r.prepare = [](model::Modules& m) {
        meshes::load(m, meshes::mesh(kSpecs[0]), model::SwanGriddata::meth_triangle);
        m.swangriddata.kvertf.allocate({2, 200}, 5);
    };
    r.reference = [] { swancreateedges_(); };
    r.port = [](model::Modules& m, fortran::Io& io) { swancreateedges(m, io); };
    EXPECT_EQ(compare("allocated", r), "");
}

TEST(SwanCreateEdges, MoreThanTenFaces) {
    EXPECT_EQ(create_edges("fan-11", meshes::fan(11)), "");
}

TEST(SwanGridTopology, Grids) {
    for (std::size_t k = 0; k < kSpecs.size(); ++k) {
        EXPECT_EQ(topology("grid-" + std::to_string(k), meshes::mesh(kSpecs[k])), "") << k;
    }
    // A grid of acute triangles only, and the fan.
    EXPECT_EQ(topology("fan", meshes::fan(7)), "");
    // Each grid generator's name in PRINT, and an unknown one.
    const meshes::Mesh mesh = meshes::mesh(kSpecs[0]);
    for (const int generator :
         {model::SwanGriddata::meth_adcirc, model::SwanGriddata::meth_easy, 0}) {
        EXPECT_EQ(topology("generator-" + std::to_string(generator), mesh, generator), "");
    }
    EXPECT_EQ(topology("trace", mesh, model::SwanGriddata::meth_triangle, 1), "");
}

TEST(SwanGridTopology, Errors) {
    // A cell that runs clockwise among counterclockwise ones: SwanGridFace
    // stops, with GRIDOBJECT half set, which SwanPrintGridInfo would then
    // read; SwanGridFace alone.
    meshes::Mesh mesh = meshes::mesh(kSpecs[0]);
    std::swap(mesh.cells[5][1], mesh.cells[5][2]);
    Call r;
    r.prepare = [mesh](model::Modules& m) {
        meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
        auto& g = m.swangriddata;
        differential::store(m);
        swancreateedges_();
        differential::load(m);
        auto& grid = m.swangridobjects.gridobject;
        grid.vert_grid.allocate({g.nverts});
        grid.cell_grid.allocate({g.ncells});
        grid.face_grid.allocate({g.nfaces});
        differential::store(m);
        swangridvert_(&g.nverts, g.xcugrd.data(), g.ycugrd.data(), g.vmark.data());
        swangridcell_(&g.ncells, &g.nverts, g.xcugrd.data(), g.ycugrd.data(), g.kvertc.data());
        differential::load(m);
        meshes::defined_topology(m);
    };
    r.reference = [] {
        model::Modules m;
        differential::load(m);
        const auto& g = m.swangriddata;
        swangridface_(&g.nfaces, &g.ncells, &g.nverts, g.xcugrd.data(), g.ycugrd.data(),
                      g.kvertf.data());
    };
    r.port = [](model::Modules& m, fortran::Io& io) {
        const auto& g = m.swangriddata;
        swangridface(m, io, g.nfaces, g.ncells, g.nverts, g.xcugrd.data(), g.ycugrd.data(),
                     g.kvertf.data());
    };
    r.skip_gridobject = true;
    EXPECT_EQ(compare("clockwise", r), "");
}

// Two cells of no area beside a counterclockwise one: a sliver whose
// centroid lies on its boundary face, which gets no distance to it, and a
// second sliver on the first, through a vertex at the same place as
// another, with the same centroid, so that their shared face gets none
// between theirs. SwanGridCell divides by their areas, and both sides keep
// the infinities and NaNs that gives.
TEST(SwanGridTopology, DegenerateCells) {
    meshes::Mesh mesh;
    mesh.xy = {{0.F, 0.F}, {20.F, 0.F}, {10.F, 10.F}, {10.F, 0.F}, {20.F, 0.F}};
    mesh.marker = {1, 1, 1, 1, 1};
    mesh.cells = {{1, 2, 3}, {2, 1, 4}, {4, 1, 5}};
    EXPECT_EQ(topology("degenerate", mesh), "");
}

// SwanInitCompGrid on a grid that the reference's topology built, with
// GRIDOBJECT's NOC set by hand where given.
std::string init(const std::string& name, const meshes::Mesh& mesh, bool partitioned, int itest,
                 const std::function<void(model::Modules&)>& change = {}) {
    Call r;
    r.prepare = [mesh, change](model::Modules& m) {
        meshes::load(m, mesh, model::SwanGriddata::meth_triangle);
        m.swcomm3.mdc = 12;
        m.swcomm3.msc = 7;
        meshes::reference_topology(m);
        if (change) {
            change(m);
        }
    };
    std::array<int, 7> logcom_ref{1, 1, 1, 0, 1, 0, partitioned ? 1 : 0};
    std::array<bool, 7> logcom_port{true, true, true, false, true, false, partitioned};
    r.reference = [&logcom_ref] { swaninitcompgrid_(logcom_ref.data()); };
    r.port = [&logcom_port](model::Modules& m, fortran::Io& io) {
        swaninitcompgrid(m, io, logcom_port.data());
    };
    r.more = [&] {
        std::string report;
        for (std::size_t k = 0; k < 7; ++k) {
            if ((logcom_ref[k] != 0) != logcom_port[k]) {
                report += "LOGCOM(" + std::to_string(k + 1) + ") differs\n";
            }
        }
        return report;
    };
    r.itest = itest;
    return compare(name, r);
}

TEST(SwanInitCompGrid, Grids) {
    const meshes::Mesh mesh = meshes::mesh(kSpecs[1]);
    EXPECT_EQ(init("plain", mesh, false, 0), "");
    EXPECT_EQ(init("partitioned", mesh, true, 0), "");
    // AC2 and KGRPNT allocated already.
    EXPECT_EQ(init("allocated", mesh, false, 0,
                   [](model::Modules& m) {
                       m.m_genarr.ac2.allocate({12, 7, m.swangriddata.nverts}, 3.F);
                       m.m_genarr.kgrpnt.allocate({2, 2}, 1);
                   }),
              "");
    // Acute triangles only: a fan of seven.
    EXPECT_EQ(init("acute", meshes::fan(7), false, 0), "");
}

TEST(SwanInitCompGrid, Checks) {
    // An interior vertex with three cells, and one with eleven, at TEST
    // levels below 30, from 30, and from 100, where the obtuse angles of a
    // stretched fan show too.
    const auto three = [](model::Modules& m) {
        m.swangriddata.vmark(1) = 0;
        m.swangridobjects.gridobject.vert_grid(1).noc = 3;
        m.swangridobjects.gridobject.vert_grid(4).noc = 11;
    };
    const meshes::Mesh mesh = meshes::mesh(kSpecs[0]);
    for (const int itest : {0, 30, 100}) {
        EXPECT_EQ(init("noc-" + std::to_string(itest), mesh, false, itest, three), "") << itest;
    }
    // Squashed fans, with angles over 143 degrees, and at 0.1 one of about
    // 140.6 degrees, just below.
    for (const float squash : {0.05F, 0.1F}) {
        meshes::Mesh obtuse = meshes::fan(9);
        for (auto& xy : obtuse.xy) {
            xy[1] = squash * xy[1];
        }
        const std::string name = "obtuse-" + std::to_string(squash);
        EXPECT_EQ(init(name + "-0", obtuse, false, 0), "");
        EXPECT_EQ(init(name + "-100", obtuse, false, 100), "");
    }
}

}  // namespace
}  // namespace barracuda::swan
