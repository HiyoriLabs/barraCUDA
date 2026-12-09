#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Unstructured grids for the tests of SWAN's unstructured routines. A grid
// of nx by ny squares, its vertices jittered (the boundary's only along the
// boundary), each square cut along a random diagonal into two triangles
// counterclockwise, blocks of squares left out for islands and bays, with
// boundary markers: 1 on the side x = 0, 2 elsewhere. Or a fan of triangles
// around one vertex.
//
// GRIDOBJECT is what the reference's SwanCreateEdges and SwanGridTopology
// make of a grid, with zero for the components SWAN leaves unset
// (defined_topology), as the port has them.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "model/modules.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
void swancreateedges_();
void swangridtopology_();
}

namespace barracuda::differential::meshes {

// A block of squares (i0, i1, j0, j1): squares i0 <= i < i1, j0 <= j < j1.
using Block = std::array<int, 4>;

struct Spec {
    int nx = 6;
    int ny = 4;
    float spacing = 100.F;
    // The largest jitter of an interior vertex, a fraction of spacing.
    float jitter = 0.25F;
    unsigned seed = 1;
    std::vector<Block> holes{};
    // Mirror the grid in x, so that every cell runs clockwise.
    bool mirrored = false;
    // Number the vertices in a random order.
    bool shuffled = false;
    int generator = model::SwanGriddata::meth_triangle;
};

struct Mesh {
    std::vector<std::array<float, 2>> xy;
    std::vector<int> marker;
    std::vector<std::array<int, 3>> cells;
};

inline Mesh mesh(const Spec& s) {
    std::mt19937 rng(s.seed);
    std::uniform_real_distribution<float> jitter(-s.jitter, s.jitter);
    const auto removed = [&s](int i, int j) {
        for (const Block& b : s.holes) {
            if (i >= b[0] && i < b[1] && j >= b[2] && j < b[3]) {
                return true;
            }
        }
        return false;
    };
    // The triangles, by the grid indices of their corners.
    std::vector<std::array<std::array<int, 2>, 3>> triangles;
    for (int j = 0; j < s.ny; ++j) {
        for (int i = 0; i < s.nx; ++i) {
            const bool diagonal = std::uniform_int_distribution<int>(0, 1)(rng) == 0;
            if (removed(i, j)) {
                continue;
            }
            const std::array<int, 2> p00{i, j};
            const std::array<int, 2> p10{i + 1, j};
            const std::array<int, 2> p11{i + 1, j + 1};
            const std::array<int, 2> p01{i, j + 1};
            if (diagonal) {
                triangles.push_back({p00, p10, p11});
                triangles.push_back({p00, p11, p01});
            } else {
                triangles.push_back({p00, p10, p01});
                triangles.push_back({p10, p11, p01});
            }
        }
    }
    // The vertices the triangles use, in order of rows, or shuffled.
    std::vector<int> number(static_cast<std::size_t>((s.nx + 1) * (s.ny + 1)), 0);
    const auto index = [&s](const std::array<int, 2>& p) {
        return static_cast<std::size_t>(p[0] + ((s.nx + 1) * p[1]));
    };
    std::vector<std::array<int, 2>> used;
    for (const auto& t : triangles) {
        for (const auto& p : t) {
            if (number[index(p)] == 0) {
                number[index(p)] = -1;
                used.push_back(p);
            }
        }
    }
    std::sort(used.begin(), used.end(), [](const auto& a, const auto& b) {
        return a[1] != b[1] ? a[1] < b[1] : a[0] < b[0];
    });
    if (s.shuffled) {
        std::shuffle(used.begin(), used.end(), rng);
    }
    Mesh m;
    for (std::size_t k = 0; k < used.size(); ++k) {
        number[index(used[k])] = static_cast<int>(k) + 1;
    }
    // A vertex is on the boundary if an edge of it has one triangle.
    std::vector<int> edges(number.size() * number.size(), 0);
    for (const auto& t : triangles) {
        for (std::size_t k = 0; k < 3; ++k) {
            const std::size_t a = index(t[k]);
            const std::size_t b = index(t[(k + 1) % 3]);
            ++edges[(std::min(a, b) * number.size()) + std::max(a, b)];
        }
    }
    std::vector<bool> boundary(number.size(), false);
    for (std::size_t a = 0; a < number.size(); ++a) {
        for (std::size_t b = a + 1; b < number.size(); ++b) {
            if (edges[(a * number.size()) + b] == 1) {
                boundary[a] = true;
                boundary[b] = true;
            }
        }
    }
    for (const auto& p : used) {
        const bool outer = p[0] == 0 || p[1] == 0 || p[0] == s.nx || p[1] == s.ny;
        float dx = jitter(rng);
        float dy = jitter(rng);
        if (p[0] == 0 || p[0] == s.nx) {
            dx = 0.F;
        }
        if (p[1] == 0 || p[1] == s.ny) {
            dy = 0.F;
        }
        if (boundary[index(p)] && !outer) {
            dx = 0.F;
            dy = 0.F;
        }
        float x = s.spacing * (static_cast<float>(p[0]) + dx);
        const float y = s.spacing * (static_cast<float>(p[1]) + dy);
        if (s.mirrored) {
            x = -x;
        }
        m.xy.push_back({x, y});
        m.marker.push_back(!boundary[index(p)] ? 0 : p[0] == 0 ? 1 : 2);
    }
    for (const auto& t : triangles) {
        m.cells.push_back({number[index(t[0])], number[index(t[1])], number[index(t[2])]});
    }
    return m;
}

// A fan of n triangles counterclockwise around vertex 1, at the origin.
inline Mesh fan(int n, float radius = 100.F) {
    Mesh m;
    m.xy.push_back({0.F, 0.F});
    m.marker.push_back(0);
    for (int k = 0; k < n; ++k) {
        const double angle = (2. * M_PI * k) / n;
        m.xy.push_back({static_cast<float>(static_cast<double>(radius) * std::cos(angle)),
                        static_cast<float>(static_cast<double>(radius) * std::sin(angle))});
        m.marker.push_back(1);
    }
    for (int k = 0; k < n; ++k) {
        m.cells.push_back({1, 2 + k, 2 + ((k + 1) % n)});
    }
    return m;
}

// SwanGriddata of the mesh, as SWAN's readers leave it: nothing else.
inline void load(model::Modules& m, const Mesh& mesh, int generator) {
    auto& g = m.swangriddata;
    g.grid_generator = generator;
    g.nverts = static_cast<int>(mesh.xy.size());
    g.ncells = static_cast<int>(mesh.cells.size());
    g.xcugrd.allocate({g.nverts});
    g.ycugrd.allocate({g.nverts});
    g.vmark.allocate({g.nverts});
    for (int i = 1; i <= g.nverts; ++i) {
        const auto k = static_cast<std::size_t>(i - 1);
        g.xcugrd(i) = mesh.xy[k][0];
        g.ycugrd(i) = mesh.xy[k][1];
        g.vmark(i) = mesh.marker[k];
    }
    g.kvertc.allocate({3, g.ncells});
    for (int c = 1; c <= g.ncells; ++c) {
        for (int k = 1; k <= 3; ++k) {
            g.kvertc(k, c) =
                mesh.cells[static_cast<std::size_t>(c - 1)][static_cast<std::size_t>(k - 1)];
        }
    }
}

// Zero for what SwanGridTopology leaves unset: of a vertex, its cells past
// NOC, and of its cells all but CELLID and NEXTCELL, FULLUPDATED, UPDATED and
// the attributes past VBC that SwanBpntlist has not set; of a cell, its
// geometry and faces past its third vertex, its faces' attributes but their
// vertices and number, NEXTCELL and UPDATED.
inline void defined_topology(model::Modules& m, bool bpol = false) {
    using G = model::SwanGridobjects;
    auto& grid = m.swangridobjects.gridobject;
    if (grid.vert_grid.allocated()) {
        for (int i = 1; i <= static_cast<int>(grid.vert_grid.size()); ++i) {
            model::Verttype& v = grid.vert_grid(i);
            const int noc = std::clamp(v.noc, 0, G::maxvertcell);
            for (int jc = 1; jc <= G::maxvertcell; ++jc) {
                model::Celltype kept{};
                if (jc <= noc) {
                    kept.atti(G::cellid) = v.cell(jc).atti(G::cellid);
                    kept.atti(G::nextcell) = v.cell(jc).atti(G::nextcell);
                }
                v.cell(jc) = kept;
            }
            v.fullupdated = false;
            v.updated.fill(0);
            v.atti(G::vertf1) = 0;
            v.atti(G::vertf2) = 0;
            if (!bpol) {
                v.atti(G::bpol) = 0;
            }
        }
    }
    if (grid.cell_grid.allocated()) {
        for (int i = 1; i <= static_cast<int>(grid.cell_grid.size()); ++i) {
            model::Celltype& c = grid.cell_grid(i);
            for (int k = 4; k <= G::maxcellvert; ++k) {
                c.geom(k) = model::Geomtype{};
            }
            for (int k = 1; k <= G::maxcellface; ++k) {
                model::Facetype kept{};
                if (k <= 3) {
                    for (const int a : {G::faceid, G::facev1, G::facev2}) {
                        kept.atti(a) = c.face(k).atti(a);
                    }
                }
                c.face(k) = kept;
            }
            c.atti(G::nextcell) = 0;
            c.updated.fill(0);
        }
    }
}

// The reference's SwanCreateEdges and SwanGridTopology on m's grid, with
// zero for what they leave unset. They write to PRINTF.
inline void reference_topology(model::Modules& m) {
    differential::store(m);
    swancreateedges_();
    swangridtopology_();
    differential::load(m);
    defined_topology(m);
}

}  // namespace barracuda::differential::meshes
