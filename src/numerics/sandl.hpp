#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SANDL (swancom5.ftn): propagation in geographic space with the third order
// Stelling and Leendertse scheme (S&L), for nonstationary runs, as matrix
// coefficients at the centre of the stencil. For the bins between idcmin
// and idcmax up to frequency isstop, the main diagonal imatda gains the
// outflow and the time derivative, and the right-hand side imatra the inflow
// from the upwind points (velocities cax and cay, action density ac2), the
// terms at the old time level (cax1, cay1 and ac1) and the old action
// density; on the host (model::kRecordAdddis), trac0 and trac1 gain them too.
// With a wave age (WAVAGE), the right-hand side also gains the
// anti-garden-sprinkler diffusion, from the group velocities cgo and the
// direction functions spcdir. Warns once a process if the Courant number of
// the fastest waves exceeds 10.
//
// In the CUDA backend's normal device image (BARRACUDA_DEVICE_FAST,
// mathlib/hd.hpp), cax and cay are the new time level's StencilVelocities,
// and SANDL makes the old level's from cgo1, the old group velocities at the
// stencil (MSC x MICMAX, of which it reads points 2 to 5), and the old
// current's components ux1 and uy1 (MCGRD). A device can't write, so its
// SANDL notes a Courant number over 10 (note_sandl_courant), and the CUDA
// backend warns after the sweep (sandl_courant_warning), or, in the
// diagnostic image's serial mode, among the sweep's writes where SWAN does.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "numerics/sproxy.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sandl(
    model::Sweep& m, fortran::Io& io, int isstop, const int* idcmin_, const int* idcmax_,
    const float* cgo_, const float* cax_, const float* cay_, const float* ac2_, const float* ac1_,
    float* imatra_, float* imatda_, const float* rdx_, const float* rdy_, const float* cax1_,
    const float* cay1_, const float* spcdir_, float* trac0_,
    float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax, const StencilVelocities& cay,
                                      const float* cgo1, const float* ux1, const float* uy1));
BARRACUDA_SWEEP_HOST(sandl)

// SANDL's warning of a Courant number over 10, unless SANDL or this has
// given it already in this process.
void sandl_courant_warning(model::Modules& m, fortran::Io& io);

#if defined(__CUDACC__)
// Notes, for the CUDA backend, that a point of the sweep met a Courant number
// over 10, or records the warning in the diagnostic image's serial mode
// (backend/cuda/cuda_backend.cu).
__device__ void note_sandl_courant();
#endif

}  // namespace barracuda::swan
