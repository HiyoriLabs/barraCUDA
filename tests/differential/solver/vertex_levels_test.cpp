// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The refined levels of an unstructured grid's sweeps, on the vertex lists
// that SwanVertlist makes of random meshes with islands, numbered at random
// and mirrored, for 1 to 4 sweeps: every vertex once, no two vertices of a
// cell in one level, FLIST's order between the levels and within each, and
// each vertex one level above its highest earlier neighbour. The levels are
// at least as many as SWAN's own fronts, which look at fewer neighbours.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "model/modules.hpp"
#include "solver/swanvertlist.hpp"
#include "solver/vertex_levels.hpp"
#include "support/sides.hpp"

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;
using model::SwanGridobjects;

// What is wrong with the levels of sweep swpdir, empty if nothing.
std::string check(const model::Modules& m, int swpdir) {
    const int nverts = m.swangriddata.nverts;
    const auto& flist = m.swancompdata.flist;
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const VertexLevels levels = refined_levels(m, swpdir);
    const auto at = [](int v) { return static_cast<std::size_t>(v - 1); };

    std::vector<int> pos(static_cast<std::size_t>(nverts), 0);
    for (int j = 1; j <= nverts; ++j) {
        pos[at(flist(j, swpdir))] = j;
    }
    std::vector<int> level(static_cast<std::size_t>(nverts), 0);
    if (levels.starts.front() != 0 ||
        levels.starts.back() != static_cast<int>(levels.vertices.size()) ||
        static_cast<int>(levels.vertices.size()) != nverts) {
        return "the levels do not hold every vertex";
    }
    for (int l = 1; l <= levels.count(); ++l) {
        const auto first = static_cast<std::size_t>(levels.starts[at(l)]);
        const auto last = static_cast<std::size_t>(levels.starts[static_cast<std::size_t>(l)]);
        if (first >= last) {
            return "level " + std::to_string(l) + " is empty";
        }
        for (std::size_t i = first; i < last; ++i) {
            const int v = levels.vertices[i];
            if (level[at(v)] != 0) {
                return "vertex " + std::to_string(v) + " twice";
            }
            level[at(v)] = l;
            if (i > first && pos[at(v)] < pos[at(levels.vertices[i - 1])]) {
                return "level " + std::to_string(l) + " out of FLIST's order";
            }
        }
    }
    for (int v = 1; v <= nverts; ++v) {
        int highest = 0;
        for (int jc = 1; jc <= vert(v).noc; ++jc) {
            const int icell = vert(v).cell(jc).atti(SwanGridobjects::cellid);
            for (const int a :
                 {SwanGridobjects::cellv1, SwanGridobjects::cellv2, SwanGridobjects::cellv3}) {
                const int u = cell(icell).atti(a);
                if (u == v) {
                    continue;
                }
                if ((pos[at(u)] < pos[at(v)]) != (level[at(u)] < level[at(v)])) {
                    return "vertices " + std::to_string(u) + " and " + std::to_string(v) +
                           " against FLIST's order";
                }
                if (pos[at(u)] < pos[at(v)]) {
                    highest = std::max(highest, level[at(u)]);
                }
            }
        }
        if (level[at(v)] != highest + 1) {
            return "vertex " + std::to_string(v) + " not one above its neighbours";
        }
    }
    if (levels.count() < m.swancompdata.nfront(swpdir)) {
        return "fewer levels than SWAN's fronts";
    }
    return {};
}

// The levels of each sweep of a mesh, in a child process whose files the
// sides harness keeps apart.
std::string levels(const std::string& name, const meshes::Spec& spec, int nsweep, float asort) {
    model::Modules m;
    std::string problems;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        meshes::load(m, meshes::mesh(spec), spec.generator);
        meshes::reference_topology(m);
        (void)differential::io::reference_close(differential::sides::kPrintUnit);
        m.swangriddata.nsweep = nsweep;
        m.swangriddata.asort = asort;
    };
    c.reference = [] {};
    c.port = [&](fortran::Io& io) {
        std::vector<float> compda(1, 0.F);
        swanvertlist(m, io, compda.data());
        for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
            const std::string problem = check(m, swpdir);
            if (!problem.empty()) {
                problems += "sweep " + std::to_string(swpdir) + ": " + problem + "\n";
            }
        }
    };
    c.differences = [&] { return problems; };
    return differential::sides::compare(name, c);
}

TEST(VertexLevels, RandomMeshes) {
    const std::vector<meshes::Spec> specs = {
        {.nx = 12, .ny = 9, .seed = 41},
        {.nx = 12, .ny = 9, .seed = 42, .holes = {{3, 6, 2, 5}}, .shuffled = true},
        {.nx = 10, .ny = 11, .seed = 43, .holes = {{0, 2, 0, 3}, {7, 9, 6, 8}}, .mirrored = true},
        {.nx = 20, .ny = 4, .seed = 44, .shuffled = true},
    };
    for (std::size_t k = 0; k < specs.size(); ++k) {
        for (const int nsweep : {1, 3, 4}) {
            const std::string name = std::to_string(k) + "-" + std::to_string(nsweep);
            EXPECT_EQ(levels(name, specs[k], nsweep, 0.3F * static_cast<float>(k + 1)), "") << name;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
