// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanPrepComp (with SwanFindObstacles and SwanCrossObstacle) against the
// reference: KVERTC and KVERTF freed, ghost and exception vertices given a
// boundary condition, and the faces that obstacles of several sides cross,
// on random grids with islands and on a regular grid, where obstacles run
// along faces and through vertices; obstacles found before, none at all, and
// the trace. SwanCrossObstacle alone on random and touching segments.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/swancrossobstacle.hpp"
#include "grid/swanprepcomp.hpp"
#include "meshes.hpp"
#include "model/modules.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
void swanprepcomp_(int* cross);
int swancrossobstacle_(const float* xv, const float* yv, const float* xobs, const float* yobs);
}

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

using Polyline = std::vector<std::array<float, 2>>;

struct Prep {
    meshes::Spec spec;
    std::vector<Polyline> obstacles;
    bool obstdone = false;
    bool kvertf = true;
    int excmark = 3;
    // Vertices and the markers they get.
    std::vector<std::pair<int, int>> marks;
    int itrace = 0;
};

model::Obstdat obstacle(const Polyline& corners) {
    model::Obstdat o;
    o.ncrpts = static_cast<int>(corners.size());
    o.xcrp.allocate({o.ncrpts});
    o.ycrp.allocate({o.ncrpts});
    for (int k = 1; k <= o.ncrpts; ++k) {
        o.xcrp(k) = corners[static_cast<std::size_t>(k - 1)][0];
        o.ycrp(k) = corners[static_cast<std::size_t>(k - 1)][1];
    }
    return o;
}

std::string compare(const std::string& name, const Prep& p) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<int> port_cross;
    std::vector<int> ref_cross;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, meshes::mesh(p.spec), p.spec.generator);
        meshes::reference_topology(m);
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        auto& g = m.swangriddata;
        if (!p.kvertf && g.kvertf.allocated()) {
            g.kvertf.deallocate();
        }
        g.excmark = p.excmark;
        for (const auto& [ivert, mark] : p.marks) {
            g.vmark(ivert) = mark;
        }
        if (!p.obstacles.empty()) {
            m.swcomm3.numobs = static_cast<int>(p.obstacles.size());
            m.m_obsta.fobstac.clear();
            for (const Polyline& corners : p.obstacles) {
                m.m_obsta.fobstac.push_back(obstacle(corners));
            }
        }
        m.m_obsta.obstdone = p.obstdone;
        m.ocpcomm4.itrace = p.itrace;
        m.ocpcomm4.ltrace = p.itrace > 0;
        // What CROSS held before, which SwanFindObstacles overwrites.
        port_cross.assign(static_cast<std::size_t>(g.nfaces), -7);
        ref_cross = port_cross;
    };
    c.reference = [&] {
        differential::store(m);
        swanprepcomp_(ref_cross.data());
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swanprepcomp(port_after, io, port_cross.data());
    };
    c.differences = [&] {
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string cross = differential::mismatches<int>(port_cross, ref_cross);
        if (!cross.empty()) {
            out += "cross:" + cross + "\n";
        }
        return out;
    };
    return differential::sides::compare(name, c);
}

// Obstacles across a grid of 7 by 5 squares of 100 m: two that cross many
// faces, one with a side that ends inside a cell, one that crosses the
// faces of the first, and one wholly outside the grid.
std::vector<Polyline> obstacles() {
    return {
        {{50.F, -10.F}, {250.F, 230.F}, {480.F, 120.F}, {690.F, 470.F}},
        {{-20.F, 310.F}, {710.F, 290.F}},
        {{330.F, 140.F}, {360.F, 170.F}},
        {{120.F, 480.F}, {600.F, 20.F}},
        {{900.F, 900.F}, {1000.F, 950.F}},
    };
}

TEST(SwanPrepComp, Obstacles) {
    const std::array<meshes::Spec, 4> specs = {{
        {.nx = 7, .ny = 5, .seed = 3},
        {.nx = 7, .ny = 5, .seed = 4, .holes = {{2, 4, 1, 3}}, .shuffled = true},
        {.nx = 7, .ny = 5, .seed = 5, .holes = {{0, 2, 0, 1}, {5, 6, 3, 5}}, .mirrored = true},
        {.nx = 7, .ny = 5, .seed = 6, .generator = model::SwanGriddata::meth_adcirc},
    }};
    for (std::size_t k = 0; k < specs.size(); ++k) {
        Prep p;
        p.spec = specs[k];
        p.obstacles = obstacles();
        EXPECT_EQ(compare("grid-" + std::to_string(k), p), "") << k;
    }
}

// On a regular grid, obstacles along the faces of a column of squares, along
// a diagonal through vertices, and from vertex to vertex.
TEST(SwanPrepComp, AlongFacesAndThroughVertices) {
    Prep p;
    p.spec = {.nx = 7, .ny = 5, .jitter = 0.F, .seed = 7};
    p.obstacles = {
        {{100.F, -50.F}, {100.F, 550.F}},
        {{0.F, 0.F}, {500.F, 500.F}},
        {{200.F, 100.F}, {300.F, 200.F}, {300.F, 400.F}},
        {{0.F, 250.F}, {700.F, 250.F}},
    };
    EXPECT_EQ(compare("regular", p), "");
}

TEST(SwanPrepComp, FoundBeforeOrNone) {
    Prep p;
    p.spec = {.nx = 5, .ny = 4, .seed = 8};
    p.obstacles = obstacles();
    p.obstdone = true;
    EXPECT_EQ(compare("found-before", p), "");
    p.obstacles.clear();
    p.obstdone = false;
    EXPECT_EQ(compare("none", p), "");
}

TEST(SwanPrepComp, GhostAndExceptionVertices) {
    Prep p;
    p.spec = {.nx = 5, .ny = 4, .seed = 9};
    p.excmark = 3;
    p.marks = {{1, 3}, {2, 4}, {7, 2}, {8, 3}, {12, 99}, {13, 0}};
    p.kvertf = false;
    EXPECT_EQ(compare("marks", p), "");
}

TEST(SwanPrepComp, Trace) {
    Prep p;
    p.spec = {.nx = 3, .ny = 2, .seed = 10};
    p.obstacles = {{{20.F, 20.F}, {280.F, 180.F}, {150.F, 190.F}}};
    p.itrace = 1;
    EXPECT_EQ(compare("trace", p), "");
}

// Random segments, segments that touch at their ends or meet an end of the
// other inside it, collinear and parallel ones, and NaN.
TEST(SwanCrossObstacle, Segments) {
    model::Modules m{};
    fortran::Io io;
    std::mt19937 rng(11);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> coordinate(-100.F, 100.F);
    std::uniform_int_distribution<int> grid(-2, 2);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    int mismatches = 0;
    int crossings = 0;
    const auto check = [&](std::array<float, 2> xv, std::array<float, 2> yv,
                           std::array<float, 2> xobs, std::array<float, 2> yobs) {
        const bool port = swancrossobstacle(m, io, xv.data(), yv.data(), xobs.data(), yobs.data());
        const bool reference =
            swancrossobstacle_(xv.data(), yv.data(), xobs.data(), yobs.data()) != 0;
        if (port != reference) {
            ++mismatches;
        }
        crossings += reference ? 1 : 0;
    };
    for (int n = 0; n < 20000; ++n) {
        check({coordinate(rng), coordinate(rng)}, {coordinate(rng), coordinate(rng)},
              {coordinate(rng), coordinate(rng)}, {coordinate(rng), coordinate(rng)});
        // Corners on a coarse lattice, which touch, overlap and run parallel.
        const auto lattice = [&] { return static_cast<float>(grid(rng)) * 0.1F; };
        check({lattice(), lattice()}, {lattice(), lattice()}, {lattice(), lattice()},
              {lattice(), lattice()});
    }
    check({0.F, 1.F}, {0.F, 1.F}, {nan, 1.F}, {0.F, 0.F});
    check({0.F, 1.F}, {0.F, 1.F}, {0.F, 1.F}, {1.F, nan});
    EXPECT_EQ(mismatches, 0);
    EXPECT_GT(crossings, 1000);
}

}  // namespace
}  // namespace barracuda::swan
