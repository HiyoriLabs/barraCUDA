#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SORDUP (swancom5.ftn): propagation in geographic space with the second
// order upwind scheme SORDUP, for stationary runs only, as matrix
// coefficients at the centre of the stencil. For the bins between idcmin and
// idcmax up to frequency isstop, the main diagonal imatda gains the outflow
// and the right-hand side imatra the inflow from the upwind points one and
// two cells away (stencil points 2, 3, 6 and 7); on the host
// (model::kRecordAdddis), trac0 and trac1 gain them too.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "numerics/sproxy.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sordup(model::Sweep& m, fortran::Io& io, int isstop, const int* idcmin_,
                         const int* idcmax_, const float* cax_, const float* cay_,
                         const float* ac2_, float* imatra_, float* imatda_, const float* rdx_,
                         const float* rdy_, float* trac0_,
                         float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax,
                                                           const StencilVelocities& cay));
BARRACUDA_SWEEP_HOST(sordup)

}  // namespace barracuda::swan
