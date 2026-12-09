// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "solver/vertex_levels.hpp"

#include <algorithm>
#include <cstddef>

namespace barracuda::swan {

VertexLevels refined_levels(const model::Modules& m, int swpdir) {
    using model::SwanGridobjects;
    const int nverts = m.swangriddata.nverts;
    const auto& flist = m.swancompdata.flist;
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const auto at = [](int v) { return static_cast<std::size_t>(v - 1); };

    // Each vertex's position in FLIST, and its level.
    std::vector<int> pos(static_cast<std::size_t>(nverts), 0);
    for (int j = 1; j <= nverts; ++j) {
        pos[at(flist(j, swpdir))] = j;
    }
    std::vector<int> level(static_cast<std::size_t>(nverts), 0);
    int nlevels = 0;
    for (int j = 1; j <= nverts; ++j) {
        const int k = flist(j, swpdir);
        int lmax = 0;
        for (int jc = 1; jc <= vert(k).noc; ++jc) {
            const int icell = vert(k).cell(jc).atti(SwanGridobjects::cellid);
            for (const int a :
                 {SwanGridobjects::cellv1, SwanGridobjects::cellv2, SwanGridobjects::cellv3}) {
                const int u = cell(icell).atti(a);
                if (pos[at(u)] < j) {
                    lmax = std::max(lmax, level[at(u)]);
                }
            }
        }
        level[at(k)] = lmax + 1;
        nlevels = std::max(nlevels, lmax + 1);
    }

    // The vertices by level, each level in FLIST's order.
    VertexLevels levels;
    levels.starts.assign(static_cast<std::size_t>(nlevels) + 1, 0);
    for (int v = 1; v <= nverts; ++v) {
        ++levels.starts[static_cast<std::size_t>(level[at(v)])];
    }
    for (std::size_t l = 1; l < levels.starts.size(); ++l) {
        levels.starts[l] += levels.starts[l - 1];
    }
    levels.vertices.assign(static_cast<std::size_t>(nverts), 0);
    std::vector<int> fill(levels.starts.begin(), levels.starts.end() - 1);
    for (int j = 1; j <= nverts; ++j) {
        const int k = flist(j, swpdir);
        levels.vertices[static_cast<std::size_t>(fill[at(level[at(k)])]++)] = k;
    }
    return levels;
}

}  // namespace barracuda::swan
