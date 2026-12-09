#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCompUnstruc's work at one vertex of a sweep (SwanCompUnstruc.ftn90, the
// body of its loop VERTLOOP), which a ComputeBackend runs at the vertices of
// each sweep (ComputeBackend::sweep_vertices). At an active vertex, for each
// cell around it whose two upwave faces enclose directions of the sweep: the
// gradients of depth, wave number and current, the wave numbers and
// velocities at the vertex and its two upwave neighbours (VS and KCGRD), the
// bins of the sweep, the first estimate of a cold stationary start (SPREDT),
// the integral parameters (SINTGRL), the obstacles (SWTRCF), the transport
// and source terms, and the solution of the spectral system, followed by
// RESCALE, ADDDIS, PHILIM, WINDP3 and SWACC. Each cell it has visited is
// tagged in the vertex's UPDATED.
//
// SWAN's serial build keeps the variables of this work in SwanCompUnstruc's
// locals, which carry over from one vertex, sweep and iteration to the next:
// VertexWork holds them, so that they carry over in the same way. The
// arrays of the whole computation come through Computation.
//
// On a device each vertex of a sweep's level runs on a block of its own
// (slice F's device design): VertexWorkView holds the same variables, its
// arrays in the block's slot, which carries them over between the vertices
// the block runs, and its scalars in each lane's own copy.

#include <complex>
#include <cstddef>
#include <memory>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::swan {

// SwanCompUnstruc's scalars and small arrays that its work at the vertices
// reads and writes, which -finit-local-zero zeroes.
struct VertexScalars {
    int icell = 0;
    int iface = 0;
    int vb = 0;
    int ve = 0;
    fortran::Fixed<int, 3> v{};
    fortran::Fixed<int, 2> vu{};
    fortran::Fixed<int, 2> link{};
    int swpnr = 0;
    int iddlow = 0;
    int iddtop = 0;
    int idtot = 0;
    int isslow = 0;
    int isstop = 0;
    int istot = 0;
    int idwmin = 0;
    int idwmax = 0;
    fortran::Fixed<float, 2> rdx{};
    fortran::Fixed<float, 2> rdy{};
    float th1 = 0.F;
    float th2 = 0.F;
    float thmin = 0.F;
    float thmax = 0.F;
    float dhdx = 0.F;
    float dhdy = 0.F;
    float duxdx = 0.F;
    float duxdy = 0.F;
    float duydx = 0.F;
    float duydy = 0.F;
    float abrbot = 0.F;
    float etot = 0.F;
    float hm = 0.F;
    float hs = 0.F;
    float kmespc = 0.F;
    float kteta = 0.F;
    float qbloc = 0.F;
    float smebrk = 0.F;
    float ufric = 0.F;
    float fpm = 0.F;
    float thetaw = 0.F;
    float wind10 = 0.F;
    float rval1 = 0.F;
    float rval2 = 0.F;
    // SWAN's DUMMY, which it passes for SINTGRL's AC2TOT, SOURCE's SMESPC and
    // ETOTW, and SPREDT's and SWTRCF's grid coordinates.
    float dummy = 0.F;
    bool lpredt = false;
};

// SwanCompUnstruc's locals that its work at the vertices reads and writes.
// The arrays are those of its ALLOCATEs; a LOGICAL array is a bool array,
// as std::vector<bool> has no data(). Every element and scalar starts at zero
// (false): -finit-local-zero zeroes the reference's scalars, but not its
// ALLOCATEd arrays, which hold what the allocator returns until SWAN sets
// them (swanvertex.cpp names the elements SWAN may read before it sets
// them).
struct VertexWork : VertexScalars {
    // Sizes the arrays as SwanCompUnstruc does, from the sizes and options in
    // m: ICMAX (3) and those FAC4WW and FAC3WW set, which SwanCompUnstruc
    // sets before ComputeBackend::start.
    explicit VertexWork(const model::Modules& m);

    // The velocities, wave numbers and group velocities at the stencil's
    // three vertices, and the mud dissipation.
    fortran::Array<float, 2> cad;
    fortran::Array<float, 2> cas;
    fortran::Array<float, 3> cax;
    fortran::Array<float, 3> cay;
    fortran::Array<float, 2> cgo;
    fortran::Array<float, 2> kwave;
    fortran::Array<float, 2> dmw;

    // The bins of the sweep.
    fortran::Array<int, 1> idcmax;
    fortran::Array<int, 1> idcmin;
    fortran::Array<int, 1> iscmax;
    fortran::Array<int, 1> iscmin;
    std::unique_ptr<bool[]> anybin;

    // The system in spectral space.
    fortran::Array<float, 3> amat;
    fortran::Array<float, 2> rhs;
    fortran::Array<float, 2> ac2old;

    fortran::Array<float, 1> dkdx;
    fortran::Array<float, 1> dkdy;

    std::unique_ptr<bool[]> anywnd;
    fortran::Array<float, 3> obredf;
    fortran::Array<float, 2> reflso;
    fortran::Array<float, 2> alimw;
    std::unique_ptr<bool[]> groww;
    std::unique_ptr<bool[]> anyblk;
    fortran::Array<float, 3> fbd;

    // The terms of the vertex that ADDDIS records.
    fortran::Array<float, 3> disc0;
    fortran::Array<float, 3> disc1;
    fortran::Array<float, 3> genc0;
    fortran::Array<float, 3> genc1;
    fortran::Array<float, 3> redc0;
    fortran::Array<float, 3> redc1;
    fortran::Array<float, 3> trac0;
    fortran::Array<float, 3> trac1;
    fortran::Array<float, 2> leakcf;

    // The FFTs of the QC model (QCSOURCE, not ported yet).
    fortran::Array<double, 2> rft;
    fortran::Array<double, 2> sft;
    fortran::Array<std::complex<double>, 2> cft;
    fortran::Array<double, 1> wft;
    fortran::Array<double, 1> wsave;
    fortran::Array<float, 3> sigft;
    fortran::Array<float, 3> cgft;
    fortran::Array<std::complex<float>, 2> uxft;
    fortran::Array<std::complex<float>, 2> uyft;
    fortran::Array<std::complex<double>, 2> cfd;
    fortran::Array<double, 1> wfd;
    fortran::Array<double, 1> wsavd;

    // The quadruplets', over MSC4MI:MSC4MA by MDC4MI:MDC4MA.
    fortran::Array<float, 2> ue;
    fortran::Array<float, 2> sa1;
    fortran::Array<float, 2> sa2;
    fortran::Array<float, 2> sfnl;
    fortran::Array<float, 2> da1c;
    fortran::Array<float, 2> da1p;
    fortran::Array<float, 2> da1m;
    fortran::Array<float, 2> da2c;
    fortran::Array<float, 2> da2p;
    fortran::Array<float, 2> da2m;
    fortran::Array<float, 2> dsnl;

    // The triads' interpolation and scaling factors at the vertex. SWAN
    // leaves both unallocated for an ITRIAD other than 0, 1, 2, 3, 5 and 11.
    fortran::Array<float, 2> qtl1;
    fortran::Array<float, 2> qtl2;
};

// A work array of a block's slot on a device that the work only passes on
// whole, as SWAN passes an array to a routine; Logicals is a LOGICAL one.
template <typename T>
struct SlotArray {
    T* address = nullptr;
    [[nodiscard]] BARRACUDA_HD T* data() const { return address; }
};
struct Logicals {
    bool* address = nullptr;
    [[nodiscard]] BARRACUDA_HD bool* get() const { return address; }
};

// VertexWork on a device: the arrays of a block's slot, sized as VertexWork
// sizes them, and a lane's own copy of the scalars. The terms that only
// ADDDIS reads have elements only in the CUDA backend's mesh diagnostic
// image, the one device image of a mesh that records them
// (model::kRecordAdddis); the arrays of options the backend refuses have none.
struct VertexWorkView : VertexScalars {
    SlotArray<float> cad;
    SlotArray<float> cas;
    SlotArray<float> cax;
    SlotArray<float> cay;
    SlotArray<float> cgo;
    SlotArray<float> kwave;
    SlotArray<float> dmw;
    fortran::ArrayView<int, 1> idcmax;
    fortran::ArrayView<int, 1> idcmin;
    SlotArray<int> iscmax;
    SlotArray<int> iscmin;
    Logicals anybin;
    fortran::ArrayView<float, 3> amat;
    fortran::ArrayView<float, 2> rhs;
    SlotArray<float> ac2old;
    SlotArray<float> dkdx;
    SlotArray<float> dkdy;
    Logicals anywnd;
    fortran::ArrayView<float, 3> obredf;
    fortran::ArrayView<float, 2> reflso;
    SlotArray<float> alimw;
    Logicals groww;
    Logicals anyblk;
    SlotArray<float> fbd;
    SlotArray<float> disc0;
    SlotArray<float> disc1;
    SlotArray<float> genc0;
    SlotArray<float> genc1;
    SlotArray<float> redc0;
    SlotArray<float> redc1;
    SlotArray<float> trac0;
    SlotArray<float> trac1;
    SlotArray<float> leakcf;
    SlotArray<float> ue;
    SlotArray<float> sa1;
    SlotArray<float> sa2;
    SlotArray<float> sfnl;
    SlotArray<float> da1c;
    SlotArray<float> da1p;
    SlotArray<float> da1m;
    SlotArray<float> da2c;
    SlotArray<float> da2p;
    SlotArray<float> da2m;
    SlotArray<float> dsnl;
    fortran::ArrayView<float, 2> qtl1;
    fortran::ArrayView<float, 2> qtl2;
};

// The body of SwanCompUnstruc's VERTLOOP at vertex ivert of sweep call, with
// the computation's arrays in c and the locals in w. SWSIP adds to inocnt the
// vertices where it did not converge. SOURCE takes the quadruplets'
// coefficients in c by reference, as SWAN passes SwanCompUnstruc's, so c is
// the backend's own copy of the computation.
void swanvertex(model::Sweep& m, fortran::Io& io, const VertexSweepCall& call, int ivert,
                Computation& c, VertexWork& w, int& inocnt);

// The same on a device, on the launch's mesh and the block's stencil
// (model/mesh.hpp), with the block's slot and the lane's scalars in w. The
// lanes of the block run it together (fortran/concurrent.hpp).
#ifdef __CUDACC__
__device__ void swanvertex(model::Sweep& m, fortran::Io& io, const VertexSweepCall& call, int ivert,
                           Computation& c, VertexWorkView& w, int& inocnt);
#endif

}  // namespace barracuda::swan
