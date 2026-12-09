#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend: SWCOMP's work at the grid points on a GPU. A sweep runs
// one anti-diagonal after another, a warp for each point of a diagonal: the
// points of one diagonal depend on none of each other (docs/parity-evidence.md,
// sections 1 and 4). The warp's lanes run SWOMPU together and share out its
// DO CONCURRENT loops (fortran/concurrent.hpp). Each warp has a copy of the
// sweep's module state and SWOMPU's work arrays of its own.
//
// SWCOMP's arrays go to the device once, at start, keep Fortran's
// column-major layout there, and come back at fetch: SWCOMP fetches them at
// its end, and for snapshots. Between, only the module state of each sweep
// and the counts of the stopping criteria cross, and for De Wit's biphase
// what SWBIPM reads and writes, which runs on the host (smooth_biphase). The
// integers summed over the points add up exactly, in any order; the one
// floating-point sum over points, SACCUR's, runs on one thread in SWAN's
// order.
//
// At the end of a sweep, the module state is the copy of the warp that ran
// the sweep's last point, alone on the last diagonal. Where that point did not
// set a variable, SWAN would have left an earlier point's value. That holds
// only while nothing reads such a variable before it sets it, after a sweep
// or at a later point of one; the conformance tests (tests/gpu) check it on
// the corpus. The multiple DIA's loop over its lambdas is the exception: where
// any point of the sweep ran it, the host's module state and SWCOMP's
// coefficients of the quadruplets get SWAN's, the last lambda's, from which
// the next sweep starts.
//
// The device code comes in two images. The normal one, which the program
// links, takes the device's shortcuts (BARRACUDA_DEVICE_FAST,
// mathlib/hd.hpp). The diagnostic one is the same device code compiled again
// with BARRACUDA_DEVICE_DIAGNOSTICS, without them, linked on its own into a
// fatbinary that the programs which run it carry (CMake:
// BARRACUDA_DIAGNOSTIC_IMAGE), and that the backend loads when a computation
// needs it. Its device state, such as the scratch, is its own, set through
// its own kernels. It also records ADDDIS's terms (model::kRecordAdddis) and
// runs ADDDIS, which the normal image doesn't, so it runs the computations
// that output ADDDIS's quantities at every point (LADDS). And it alone runs
// the sweep's heavy routines (BARRACUDA_DEVICE_HEAVY, model/sweep.hpp), which
// would spill registers in the rest of the normal image's sweep kernel, so it
// runs the computations of the quasi-coherent model too. In its serial mode,
// which only DeviceImage::kSerial chooses, it runs a sweep's points one at a
// time, in SWAN's order, on one thread, with SWCOMP's arrays back on the host
// between the sweeps, so that it also runs the sweeps that write
// (sweep_output, unsupported.hpp): the host replays what they write, trace
// and report (ring.hpp).
//
// It runs the computations whose sweeps write only at test points and
// beside obstacles of d'Angremond and Van der Meer (split_admits) in its
// split sweep: each diagonal's other points at once, a warp each, then each
// point that writes (split_writers) on its own, as the serial mode would,
// with SWCOMP's arrays on the host between the sweeps as there. The host
// replays their writes in SWAN's order. Such a point writes only what it
// computes itself, or reads from its upwind neighbours, which both orders
// solve before it (docs/DEVELOPING.md). The module state at the end of a
// split sweep is the copy that ran SWAN's last point.

#include <cstdint>
#include <memory>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::backend::cuda {

// Which device image runs each computation: for kFastest the normal image,
// unless the computation needs the diagnostic one; for kDiagnostic the
// diagnostic image always, and for kSerial its serial mode always, which
// alone runs the computations whose sweeps write at every point.
enum class DeviceImage : std::uint8_t { kFastest, kDiagnostic, kSerial };

class CudaBackend final : public swan::ComputeBackend {
public:
    // Computes on CUDA device device, with the device images that image
    // chooses. Throws std::runtime_error where it needs the diagnostic image
    // and the program has none.
    explicit CudaBackend(int device = 0, DeviceImage image = DeviceImage::kFastest);
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;
    CudaBackend(CudaBackend&&) = delete;
    CudaBackend& operator=(CudaBackend&&) = delete;
    ~CudaBackend() override;

    // Throws std::runtime_error with unsupported_quasi_coherent(m, after)
    // (unsupported.hpp) if the device cannot run the quasi-coherent model
    // SWQCINIT sets up.
    void admit_quasi_coherent(const model::Modules& m, bool after) override;
    // Throws std::runtime_error with unsupported(m, computation)
    // (unsupported.hpp) if the device cannot run this computation.
    void start(const model::Modules& m, const swan::Computation& computation) override;
    // The exact quadruplets (solver/compute_backend.hpp). The first throws
    // std::runtime_error where a device can't run them as XNL_INIT is about
    // to set them up (xnl_admission, physics/xnl_tables.hpp). The second
    // throws where it can't as XNL_INIT has set them up, naming the files
    // XNL_INIT left, and otherwise gives the sweeps XNL_INIT's interaction
    // grids, as tables on the device (xnl_tables).
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override;
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override;
    void start_iteration(const model::Modules& m) override;
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override;
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override;
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override;
    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override;
    // An unstructured grid's sweeps run their refined levels on the device
    // (vertex_sweep.hpp); its stopping criteria run on the host, which
    // fetch_action_density gives AC2 first.
    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override;
    void start_vertex_iteration(const model::Modules& m) override;
    void tag_vertices(model::Modules& m) override;
    void fetch_action_density() override;
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override;
    void fetch() override;

    // How many levels of an unstructured grid's sweeps have run on the
    // device, for the tests.
    [[nodiscard]] long long vertex_launches() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace barracuda::backend::cuda
