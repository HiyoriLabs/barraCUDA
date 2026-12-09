#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The refined levels of a sweep of an unstructured grid, in which a device
// may update the vertices of a level at once and still give SWAN's results
// (docs/parity-evidence.md, experiment 6). Walking FLIST, the order SWAN's sweep
// visits the vertices in, a vertex's level is one more than the highest level
// of the vertices of its cells that come earlier in FLIST. No two vertices of
// a cell then share a level, and every two keep FLIST's order, so that each
// vertex reads its neighbours' values as SWAN's serial sweep does. SWAN's own
// levels, its fronts, look at one neighbour of each cell only, and do not.

#include <vector>

#include "model/modules.hpp"

namespace barracuda::swan {

struct VertexLevels {
    // The vertices, level after level, each level in FLIST's order.
    std::vector<int> vertices;
    // Where each level starts in vertices, and one past the last level's end.
    std::vector<int> starts;

    [[nodiscard]] int count() const { return static_cast<int>(starts.size()) - 1; }
};

// The refined levels of sweep swpdir, from SwanVertlist's FLIST and the grid
// objects.
VertexLevels refined_levels(const model::Modules& m, int swpdir);

}  // namespace barracuda::swan
