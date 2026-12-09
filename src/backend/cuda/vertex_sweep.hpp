#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend's sweeps of an unstructured grid (slice F's device
// design): SwanCompUnstruc's work at the vertices (solver/swanvertex.hpp) in
// each sweep's refined levels (solver/vertex_levels.hpp), one launch for each
// level, whose blocks, a warp each, run the level's vertices at once.
//
// The kernels (vertex_kernels.hpp) are in the mesh image, a device image of
// their own, device-linked apart from the normal image's so that they can't
// change what its optimiser inlines into sweep_diagonal
// (docs/DEVELOPING.md). A computation that the diagnostic image runs
// (cuda_backend.hpp) runs in the mesh diagnostic image: the same kernels,
// compiled with BARRACUDA_DEVICE_DIAGNOSTICS and device-linked with the
// diagnostic image's other objects, whose slots hold the terms that ADDDIS
// reads too. The backend loads an image as a library and sets its own copies
// of the scratch and the module arrays at every sweep.
//
// A block keeps the work arrays and scalars of the vertices it runs in a slot
// of its own, which carries them over from one level to the next, as
// SwanCompUnstruc's locals carry over from one vertex to the next; and a copy
// of the sweep's module state, which starts as the sweep's. Each vertex sets
// what it reads of them first. After the sweep, each variable of the module
// state that the vertices set, and the stencil VS, holds what the last vertex
// in FLIST's order to set it left, as after SWAN's serial sweep; TESTFL holds
// the last active vertex's.
//
// The mesh goes to the device when it changes, and the vertices' ACTIVE at
// each computation. Their tags UPDATED stay on the device: nothing on the
// host reads them, and tag() sets them afresh at each iteration.

#include <cstddef>
#include <memory>

#include "backend/cuda/dia_sets.hpp"
#include "fortran/io.hpp"
#include "model/mesh.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "model/sweep_arrays.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::backend::cuda {

class Ring;

class VertexSweeps {
public:
    VertexSweeps();
    VertexSweeps(const VertexSweeps&) = delete;
    VertexSweeps& operator=(const VertexSweeps&) = delete;
    VertexSweeps(VertexSweeps&&) = delete;
    VertexSweeps& operator=(VertexSweeps&&) = delete;
    ~VertexSweeps();

    // For a computation on the mesh of m, whose arrays are on the device in
    // c: the mesh, the vertices' ACTIVE, each sweep's levels, and the blocks'
    // slots, with scratch bytes each for their Automatic arrays; in the mesh
    // diagnostic image if diagnostic, and in the mesh image if not.
    void start(const model::Modules& m, const swan::Computation& c, std::size_t scratch,
               bool diagnostic);
    // ComputeBackend::start_vertex_iteration and tag_vertices on the device.
    void start_iteration(const model::Modules& m);
    void tag(const model::Modules& m);
    // ComputeBackend::sweep_vertices, from the sweep's module state in master
    // and its module arrays, with MDIA's tables in dia, on the device with its
    // arrays there. Writes the module state and VS that the sweep leaves to
    // m.
    void sweep(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call, int& inocnt,
               model::Sweep* master, model::SweepArrays arrays, DiaTables dia);
    // The same in the serial mode (DeviceImage::kSerial), in the mesh
    // diagnostic image: the vertices one at a time, in call.vertices' order,
    // FLIST's, on one thread with ring attached, whose writes, traces and
    // messages the host drains while they run and replays after the sweep's
    // module state, as the regular grids' serial mode does.
    void sweep_serially(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt, model::Sweep* master, model::SweepArrays arrays, DiaTables dia,
                        Ring& ring);

    // How many levels the sweeps have launched, for the tests.
    [[nodiscard]] long long launches() const;

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace barracuda::backend::cuda
