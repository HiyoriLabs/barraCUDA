#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCompUnstruc's start of an iteration on an unstructured grid, vertex by
// vertex, for the backends (ComputeBackend::start_vertex_iteration and
// tag_vertices). Every step is a store, so the vertices may go in any order.

#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::swan {

// Before the iteration's host work at vertex ivert, of nverts: the source
// terms that a vertex's first cell keeps for its others, the output
// quantities that the sweeps accumulate, and the counters of the limiter and
// the rescaling.
BARRACUDA_HD void start_vertex_iteration(const model::Swcomm3& c3, const Computation& c, int nverts,
                                         int ivert);

// After the iteration's host work at a vertex: none of its cells tagged as
// updated, as no sweep has visited them; but a dry vertex's cells all tagged,
// and its spectrum, spectrum values at ac2, zero, as no sweep updates it.
// Vertex gives noc(), active(), cellid(jc), and updated(jc) to assign.
template <typename Vertex>
BARRACUDA_HD void tag_vertex(const Vertex& vertex, float* ac2, int spectrum) {
    const int noc = vertex.noc();
    for (int jc = 1; jc <= noc; ++jc) {
        vertex.updated(jc) = 0;
    }
    if (!vertex.active()) {
        for (int jc = 1; jc <= noc; ++jc) {
            vertex.updated(jc) = vertex.cellid(jc);
        }
        for (int k = 0; k < spectrum; ++k) {
            ac2[k] = 0.F;
        }
    }
}

// A vertex of the host's GRIDOBJECT, for tag_vertex.
class HostVertex {
public:
    explicit HostVertex(model::Verttype& v) : v_(v) {}
    [[nodiscard]] int noc() const { return v_.noc; }
    [[nodiscard]] bool active() const { return v_.active; }
    [[nodiscard]] int cellid(int jc) const {
        return v_.cell(jc).atti(model::SwanGridobjects::cellid);
    }
    [[nodiscard]] int& updated(int jc) const { return v_.updated(jc); }

private:
    model::Verttype& v_;
};

}  // namespace barracuda::swan
