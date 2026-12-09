#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSD (swancom5.ftn): propagation in direction space at the centre of the
// stencil, d(CAD N)/dtheta, as matrix coefficients. The lower, main and
// upper diagonals imatla, imatda and imatua and the right-hand side imatra
// gain the terms for the bins of anybin between idcmin and idcmax, up to
// frequency isstop; on the host (model::kRecordAdddis), trac0 and trac1 gain
// them too. PNUMS(6) blends central (0) and upwind (1) differences over
// directions dd apart. On a sector rather than the full circle, flow out of
// an edge is upwind and, on the host, its rate goes to leakc1.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void strsd(model::Sweep& m, fortran::Io& io, float dd, const int* idcmin_,
                        const int* idcmax_, const float* cad_, float* imatla_, float* imatda_,
                        float* imatua_, float* imatra_, const float* ac2_, int isstop,
                        const bool* anybin_, float* leakc1_, float* trac0_, float* trac1_);
BARRACUDA_SWEEP_HOST(strsd)

}  // namespace barracuda::swan
