// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanBpntlist against the reference: the boundary polygons and output
// curves of random grids without islands and with one or four, numbered in
// order of rows or at random, or renumbered so that the boundary vertices
// least in x and least in y differ and either lies nearer the origin,
// mirrored so that every cell runs clockwise, and of a fan; unit squares
// whose walk meets a bridge element on each face of a cell in turn before it
// goes on, from a face away from its first vertex (REPEAT); a ring round a
// hole, whose walk goes against the faces; markers by side and island, below
// and from EXCMARK, some sides without any; an empty or a filled list of
// output point sets, BLIST allocated already, and a second call; the test
// output at ITEST 10 and 30 and the trace; and boundary markers that
// disagree with the grid: an interior vertex marked, which the walk never
// reaches before it gives up, and boundary vertices unmarked, one of which
// it lists. GRIDOBJECT is compared where SWAN sets it, BPOL included
// (meshes.hpp).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "boundary/swanbpntlist.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "model/modules.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanbpntlist_();

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

struct Polygons {
    meshes::Mesh mesh{};
    int excmark = 999;
    int itest = 0;
    int itrace = 0;
    // An output point set in the list already.
    bool filled_list = false;
    // BLIST allocated already, larger than the grid needs.
    bool allocated = false;
    // The calls, each from the state the last one left.
    int calls = 1;
};

std::string compare(const std::string& name, const Polygons& p) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::size_t nodes_before = 0;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, p.mesh, model::SwanGriddata::meth_triangle);
        meshes::reference_topology(m);
        // What the reference wrote while preparing went to init/; the sides
        // write to their own directories.
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        m.swangriddata.excmark = p.excmark;
        m.ocpcomm4.itest = p.itest;
        m.ocpcomm4.itrace = p.itrace;
        m.ocpcomm4.ltrace = p.itrace > 0;
        if (p.filled_list) {
            model::Opsdat points;
            points.psname = "P1";
            points.pstype = "P";
            points.mip = 2;
            points.xp.allocate({2}, 1.5F);
            points.yp.allocate({2}, -2.5F);
            m.outp_data.fops.assign(1, points);
            m.outp_data.lops = true;
        }
        if (p.allocated) {
            m.swancompdata.blist.allocate({60, 8}, 7);
        }
        nodes_before = m.outp_data.lops ? m.outp_data.fops.size() : 0;
    };
    c.reference = [&] {
        differential::store(m);
        for (int call = 1; call <= p.calls; ++call) {
            swanbpntlist_();
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 1; call <= p.calls; ++call) {
            swanbpntlist(port_after, io);
        }
    };
    c.differences = [&] {
        meshes::defined_topology(port_after, true);
        meshes::defined_topology(ref_after, true);
        // The reference allocates the curves without defining OPI and OPR,
        // so these are not compared.
        auto& added = ref_after.outp_data.fops;
        for (std::size_t i = nodes_before;
             i < std::min(added.size(), port_after.outp_data.fops.size()); ++i) {
            added[i].opi = port_after.outp_data.fops[i].opi;
            added[i].opr = port_after.outp_data.fops[i].opr;
        }
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

// Grids numbered in order of rows, without islands: vertex (i, j) of the
// grid is number vertex(s, i, j).
const meshes::Spec kPlain{.nx = 6, .ny = 4, .seed = 1};
const meshes::Spec kSmall{.nx = 5, .ny = 4, .seed = 9};
// The islands do not touch one another or the outer boundary, which has
// more vertices than any of them.
const meshes::Spec kOneIsland{.nx = 7, .ny = 6, .jitter = 0.3F, .seed = 3, .holes = {{2, 4, 2, 4}}};
const meshes::Spec kFourIslands{
    .nx = 9,
    .ny = 7,
    .jitter = 0.3F,
    .seed = 4,
    .holes = {{1, 2, 1, 2}, {3, 5, 2, 3}, {6, 8, 1, 3}, {2, 3, 4, 6}},
};

int vertex(const meshes::Spec& s, int i, int j) {
    return (j * (s.nx + 1)) + i + 1;
}

// The grid with vertices a and b numbered the other way round.
meshes::Mesh swapped(meshes::Mesh mesh, int a, int b) {
    const auto ka = static_cast<std::size_t>(a - 1);
    const auto kb = static_cast<std::size_t>(b - 1);
    std::swap(mesh.xy[ka], mesh.xy[kb]);
    std::swap(mesh.marker[ka], mesh.marker[kb]);
    for (auto& cell : mesh.cells) {
        for (int& v : cell) {
            if (v == a) {
                v = b;
            } else if (v == b) {
                v = a;
            }
        }
    }
    return mesh;
}

// The grid of s with its boundary marked by side, from x = 0
// counterclockwise: 1, 2, far_x and 4, the corners taking the first of their
// sides in that order; and the vertices of island k (from 0) marked
// island + k.
meshes::Mesh marked(const meshes::Spec& s, int far_x, int island) {
    meshes::Mesh mesh = meshes::mesh(s);
    const float xmax = s.spacing * static_cast<float>(s.nx);
    const float ymax = s.spacing * static_cast<float>(s.ny);
    for (std::size_t k = 0; k < mesh.xy.size(); ++k) {
        if (mesh.marker[k] == 0) {
            continue;
        }
        const auto [x, y] = mesh.xy[k];
        if (x == 0.F) {
            mesh.marker[k] = 1;
        } else if (y == 0.F) {
            mesh.marker[k] = 2;
        } else if (x == xmax) {
            mesh.marker[k] = far_x;
        } else if (y == ymax) {
            mesh.marker[k] = 4;
        } else {
            // An island's vertices keep their places on the grid.
            for (std::size_t h = 0; h < s.holes.size(); ++h) {
                const meshes::Block& b = s.holes[h];
                const float i = x / s.spacing;
                const float j = y / s.spacing;
                if (i >= static_cast<float>(b[0]) && i <= static_cast<float>(b[1]) &&
                    j >= static_cast<float>(b[2]) && j <= static_cast<float>(b[3])) {
                    mesh.marker[k] = island + static_cast<int>(h);
                }
            }
        }
    }
    return mesh;
}

// The unit square of two triangles, the first of which runs from the origin
// (vertex 1) across the diagonal, its vertices listed from position first.
// Starting at the origin, the walk takes the first two faces, on the
// boundary in that triangle, for a bridge element on its face first; then
// the right side, in the other triangle, which does not hold the origin, so
// the walk goes on to the next vertex (REPEAT).
meshes::Mesh square(int first) {
    meshes::Mesh mesh;
    mesh.xy = {{0.F, 0.F}, {100.F, 0.F}, {0.F, 100.F}, {100.F, 100.F}};
    mesh.marker = {1, 2, 1, 2};
    const std::array<std::array<int, 3>, 3> diagonal{{{1, 4, 3}, {3, 1, 4}, {4, 3, 1}}};
    mesh.cells = {diagonal[static_cast<std::size_t>(first - 1)], {1, 2, 4}};
    return mesh;
}

// A ring of eight unit squares round a square hole, numbered in rows, each
// cut from its lower right corner to its upper left one, the outer boundary
// marked 1 and the island 2. The walk starts at the origin up the left side,
// against the faces, and closes the outer polygon at the face from the
// origin to the last vertex it listed, before it walks round the island.
meshes::Mesh ring() {
    meshes::Mesh mesh;
    const auto number = [](int i, int j) { return (4 * j) + i + 1; };
    for (int j = 0; j <= 3; ++j) {
        for (int i = 0; i <= 3; ++i) {
            const bool island = (i == 1 || i == 2) && (j == 1 || j == 2);
            const bool outer = i == 0 || i == 3 || j == 0 || j == 3;
            mesh.xy.push_back({100.F * static_cast<float>(i), 100.F * static_cast<float>(j)});
            mesh.marker.push_back(island ? 2 : (outer ? 1 : 0));
        }
    }
    for (int j = 0; j <= 2; ++j) {
        for (int i = 0; i <= 2; ++i) {
            if (i == 1 && j == 1) {
                continue;
            }
            mesh.cells.push_back({number(i, j), number(i + 1, j), number(i, j + 1)});
            mesh.cells.push_back({number(i + 1, j), number(i + 1, j + 1), number(i, j + 1)});
        }
    }
    return mesh;
}

TEST(SwanBpntlist, OuterBoundary) {
    const meshes::Mesh mesh = meshes::mesh(kPlain);
    for (const int itest : {0, 10, 30}) {
        EXPECT_EQ(compare("itest-" + std::to_string(itest), {.mesh = mesh, .itest = itest}), "")
            << itest;
    }
    EXPECT_EQ(compare("trace", {.mesh = mesh, .itest = 10, .itrace = 1}), "");
    // Points on a circle round an interior vertex.
    EXPECT_EQ(compare("fan", {.mesh = meshes::fan(7), .itest = 30}), "");
}

TEST(SwanBpntlist, Islands) {
    EXPECT_EQ(compare("one", {.mesh = meshes::mesh(kOneIsland), .itest = 30}), "");
    EXPECT_EQ(compare("four", {.mesh = meshes::mesh(kFourIslands), .itest = 30}), "");
    // Walked against the faces, as far as the face from the first vertex.
    EXPECT_EQ(compare("ring", {.mesh = ring(), .itest = 30}), "");
    meshes::Spec shuffled = kFourIslands;
    shuffled.shuffled = true;
    for (const unsigned seed : {5U, 6U, 7U}) {
        shuffled.seed = seed;
        EXPECT_EQ(compare("four-shuffled-" + std::to_string(seed),
                          {.mesh = meshes::mesh(shuffled), .itest = 10}),
                  "")
            << seed;
    }
}

TEST(SwanBpntlist, FirstVertex) {
    const meshes::Mesh plain = meshes::mesh(kPlain);
    // The vertex least in x, numbered first, at (0, ~100), lies nearer the
    // origin than the one least in y, at (~200, 0).
    EXPECT_EQ(compare("nearer-in-x", {.mesh = swapped(swapped(plain, 1, vertex(kPlain, 0, 1)), 2,
                                                      vertex(kPlain, 2, 0)),
                                      .itest = 30}),
              "");
    // The one least in x at (0, ~300), the one least in y at (~100, 0).
    EXPECT_EQ(
        compare("nearer-in-y", {.mesh = swapped(plain, 1, vertex(kPlain, 0, 3)), .itest = 30}), "");
    // Mirrored: the vertices least in x lie at x = -600; the origin is least
    // in y.
    meshes::Spec mirrored = kPlain;
    mirrored.mirrored = true;
    EXPECT_EQ(compare("mirrored", {.mesh = meshes::mesh(mirrored), .itest = 30}), "");
    meshes::Spec shuffled = kPlain;
    shuffled.shuffled = true;
    for (const unsigned seed : {11U, 12U, 13U, 14U}) {
        shuffled.seed = seed;
        EXPECT_EQ(compare("shuffled-" + std::to_string(seed),
                          {.mesh = meshes::mesh(shuffled), .itest = 30}),
                  "")
            << seed;
    }
}

TEST(SwanBpntlist, Bridges) {
    for (int first = 1; first <= 3; ++first) {
        for (const int itest : {0, 30}) {
            EXPECT_EQ(compare("face-" + std::to_string(first) + "-itest-" + std::to_string(itest),
                              {.mesh = square(first), .itest = itest}),
                      "")
                << first << " " << itest;
        }
    }
}

TEST(SwanBpntlist, Markers) {
    // Each side and each island a marker of its own.
    EXPECT_EQ(compare("sides", {.mesh = marked(kFourIslands, 3, 5), .itest = 10}), "");
    // The far side x and three of the islands from EXCMARK on, and no
    // vertex marked 3.
    EXPECT_EQ(
        compare("exceptions", {.mesh = marked(kFourIslands, 999, 5), .excmark = 6, .itest = 10}),
        "");
    // The default markers, with the islands' 2 from EXCMARK on.
    EXPECT_EQ(compare("exception-2", {.mesh = meshes::mesh(kOneIsland), .excmark = 2, .itest = 10}),
              "");
}

TEST(SwanBpntlist, Lists) {
    const meshes::Mesh mesh = meshes::mesh(kOneIsland);
    EXPECT_EQ(compare("filled", {.mesh = mesh, .itest = 10, .filled_list = true}), "");
    EXPECT_EQ(compare("allocated", {.mesh = mesh, .allocated = true}), "");
    // A second call keeps BLIST and adds the curves again.
    EXPECT_EQ(compare("twice", {.mesh = mesh, .itest = 10, .calls = 2}), "");
}

TEST(SwanBpntlist, Errors) {
    // An interior vertex marked: the walk lists the boundary and then goes
    // round and round until it gives up.
    meshes::Mesh interior = meshes::mesh(kSmall);
    interior.marker[static_cast<std::size_t>(vertex(kSmall, 3, 2) - 1)] = 2;
    for (const int itest : {0, 30}) {
        EXPECT_EQ(compare("interior-" + std::to_string(itest), {.mesh = interior, .itest = itest}),
                  "")
            << itest;
    }
    // Two boundary vertices unmarked, two along from the corner at the
    // origin either way: the walk stops two vertices short, having listed
    // one of them, whichever way it goes.
    meshes::Mesh unmarked = meshes::mesh(kSmall);
    unmarked.marker[static_cast<std::size_t>(vertex(kSmall, 2, 0) - 1)] = 0;
    unmarked.marker[static_cast<std::size_t>(vertex(kSmall, 0, 2) - 1)] = 0;
    EXPECT_EQ(compare("unmarked", {.mesh = unmarked, .itest = 30}), "");
}

}  // namespace
}  // namespace barracuda::swan
