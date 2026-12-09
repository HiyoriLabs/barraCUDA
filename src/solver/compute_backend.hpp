#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The ComputeBackend port: what runs SWCOMP's work at the grid points, SWOMPU
// at the points of each sweep and the steps between the sweeps on the arrays
// it holds, and where SWCOMP's arrays are while it runs. A backend may visit
// the points in any order that gives SWAN's results: SWAN's own, or one
// anti-diagonal at a time, whose points depend on none of each other
// (docs/parity-evidence.md, sections 1 and 4). The backend owns SWOMPU's work
// arrays, which hold nothing from one point to the next.

#include <complex>
#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/convergence.hpp"

namespace barracuda::swan {

// What a computation of SWCOMP computes on, for all its sweeps: SWCOMP's
// arguments, the coefficients of the quadruplets, and the arrays SWOMPU
// fills point by point.
struct Computation {
    const float* ac1 = nullptr;
    float* ac2 = nullptr;
    float* compda = nullptr;
    const float* spcdir = nullptr;
    const float* spcsig = nullptr;
    const int* xytst = nullptr;
    int it = 0;
    const int* kgrpnt = nullptr;
    const float* xcgrid = nullptr;
    const float* ycgrid = nullptr;
    const int* cross = nullptr;

    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    float xis = 0.F;
    int* wwint = nullptr;
    float* wwawg = nullptr;
    float* wwswg = nullptr;

    float* swtsda = nullptr;
    float* memnl4 = nullptr;
    float* membrg = nullptr;
    float* memqcm = nullptr;
    float* memqcb = nullptr;
    int* islmin = nullptr;
    int* nflim = nullptr;
    int* nrscal = nullptr;
    float* memsina = nullptr;
    float* memsinb = nullptr;

    // The stopping criterion's values, and SWCOMP's ranges of grid points and
    // of rows (SWMTLB).
    Convergence convergence;
    int i1grd = 0;
    int i2grd = 0;
    int i1myc = 0;
    int i2myc = 0;

    // SwanCompUnstruc's, on an unstructured grid: URMSTOP(NVERTS), of which
    // SINTGRL sets and SOURCE reads the element of each vertex, and ACNRMS(2),
    // the infinity norms that SWACC keeps for the stopping criterion of
    // PNUMS(21) 2.
    float* urmstop = nullptr;
    float* acnrms = nullptr;

    // The quasi-coherent model's (QCSOURCE): the transforms of the
    // modulations by depth and current, and the work arrays of the FFTs of
    // the scattering and of the surf breaking.
    float* sigft = nullptr;
    float* cgft = nullptr;
    std::complex<float>* uxft = nullptr;
    std::complex<float>* uyft = nullptr;
    std::complex<double>* cft = nullptr;
    double* rft = nullptr;
    double* sft = nullptr;
    double* wft = nullptr;
    double* wsave = nullptr;
    std::complex<double>* cfd = nullptr;
    double* wfd = nullptr;
    double* wsavd = nullptr;
};

// SWCOMP's stopping criteria: SACCUR's (NUM ACCUR, PNUMS(21) 0) and SWSTPC's
// (NUM STOPC, PNUMS(21) 1).
enum class StoppingCriterion { kAccur, kStopc };

// A point of a sweep, and the anti-diagonal of the sweep it lies on: the
// index of its row plus its index in the row, in the order SWAN visits them.
struct SweepPoint {
    int ix = 0;
    int iy = 0;
    int diagonal = 0;

    friend bool operator==(const SweepPoint&, const SweepPoint&) = default;
};

// One sweep of an iteration: its direction, and its points in SWAN's order.
struct SweepCall {
    int iter = 0;
    int swpdir = 0;
    int ksx = 0;
    int ksy = 0;
    float ddx = 0.F;
    float ddy = 0.F;
    std::span<const SweepPoint> points;
};

// One sweep of an iteration on an unstructured grid (SwanCompUnstruc): its
// direction, the iteration's number of sweeps n, the sweep's central direction
// sdir, and its vertices in SWAN's order: SwanVertlist's FLIST, front after
// front.
struct VertexSweepCall {
    int iter = 0;
    int swpdir = 0;
    int n = 0;
    float sdir = 0.F;
    std::span<const int> vertices;
};

class ComputeBackend {
public:
    ComputeBackend() = default;
    ComputeBackend(const ComputeBackend&) = delete;
    ComputeBackend& operator=(const ComputeBackend&) = delete;
    ComputeBackend(ComputeBackend&&) = delete;
    ComputeBackend& operator=(ComputeBackend&&) = delete;
    virtual ~ComputeBackend() = default;

    // The quasi-coherent model, so that a backend can refuse it: SWMAIN calls
    // this before SWQCINIT sets the model up, at the first time step of each
    // computation with QC scattering (after false), and SWCOMP calls it
    // before it allocates the model's arrays and sets up the plans of its
    // transforms, with QC scattering or GEN4 (after true); both before
    // start().
    virtual void admit_quasi_coherent(const model::Modules& m, bool after) = 0;

    // Starts a computation on these arrays, with fresh work arrays for the
    // sizes in m. Until fetch(), the backend may keep the arrays in memory of
    // its own, such as a GPU's, and leave the host's copies behind.
    virtual void start(const model::Modules& m, const Computation& computation) = 0;

    // The exact quadruplets (IQUAD 51 to 53), which SWCOMP sets up with
    // XNL_INIT after start(): first this, before XNL_INIT makes, reads or
    // deletes any file, with the depths XNL_INIT gets, DEP2(2:MCGRD), so
    // that a backend can refuse them while the files are as they were.
    virtual void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io,
                                         const float* depth, int ndepth) = 0;

    // Then this, after XNL_INIT, with the error code it returned, which SWAN
    // ignores, so that a backend can take what its sweeps need of the
    // interaction grids XNL_INIT left.
    virtual void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) = 0;

    // SWCOMP's start of an iteration (solver/iteration.hpp) at every point.
    virtual void start_iteration(const model::Modules& m) = 0;

    // SWBIPM after the start of an iteration, for De Wit's biphase (IBIPH
    // 3): the biphase that the sweeps keep at each point in M_SNL3's BPHTMP,
    // averaged over the grid, or a mesh's vertices, into COMPDA's JBIPH
    // column for the iteration's sweeps. hsibc is SWBIPM's HSIBC, the bits of COMPDA's JHSIBC column,
    // which the sweeps leave as it is.
    virtual void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) = 0;

    // SWCOMP's DIFPAR, or SwanCompUnstruc's SwanDiffPar on an unstructured
    // grid, after the start of an iteration with diffraction: the diffraction
    // parameters of M_DIFFR from the computation's AC2 and depths, which the
    // iteration's sweeps read.
    virtual void diffraction_parameters(model::Modules& m, fortran::Io& io) = 0;

    // Runs SWOMPU at each point of a sweep of the computation started last,
    // and adds to inocnt the points where the SIP solver did not converge.
    virtual void sweep(model::Modules& m, fortran::Io& io, const SweepCall& call, int& inocnt) = 0;

    // Runs SwanCompUnstruc's work at each vertex of a sweep of the computation
    // started last, on an unstructured grid (swanvertex), in the order of
    // call.vertices, and adds to inocnt the vertices where SIP did not
    // converge.
    virtual void sweep_vertices(model::Modules& m, fortran::Io& io, const VertexSweepCall& call,
                                int& inocnt) = 0;

    // SWCOMP's SETUPP, after the sweeps of an iteration with set-up: the
    // wave-induced set-up from the computation's AC2, added to its depths,
    // which the stopping criterion and the next iteration read. setpda is
    // SETUPP's work array of mstpda columns.
    virtual void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) = 0;

    // SwanCompUnstruc's start of an iteration at every vertex, before its
    // host work (vertex_iteration.hpp, start_vertex_iteration).
    virtual void start_vertex_iteration(const model::Modules& m) = 0;

    // After that host work: the tags of every vertex's cells, and the spectra
    // of the dry vertices (vertex_iteration.hpp, tag_vertex).
    virtual void tag_vertices(model::Modules& m) = 0;

    // Brings the host's AC2 up to date for SwanCompUnstruc's stopping
    // criteria, which run on the host after the sweeps. They write COMPDA's
    // JDHS and JDTM, which no vertex reads: the host owns those two columns.
    virtual void fetch_action_density() = 0;

    // The stopping criterion after the sweeps of an iteration: ACCUR, the
    // percentage of the wet points where the iteration has converged.
    virtual float stopping_criterion(model::Modules& m, fortran::Io& io,
                                     StoppingCriterion criterion) = 0;

    // Brings the host's copies of the computation's arrays up to date. Until
    // the next sweep, the host may change the test points' source terms in
    // SWTSDA, as PLTSRC's spectra do between a stationary computation's
    // iterations: the sweep starts from the host's.
    virtual void fetch() = 0;
};

}  // namespace barracuda::swan
