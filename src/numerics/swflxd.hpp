#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFLXD (swancom5.ftn): propagation in direction space, implicit, as matrix
// coefficients, with a flux-limited (kappa, PNUMS(6)) correction of the
// first-order upwind scheme. For the frequencies 1 to isstop and, for each,
// the directions idcmin to idcmax that are updated in this sweep (anybin),
// the flux with the velocities cad through the upper face of each bin, and
// through the lower face of the first one, goes to the main diagonal imatda
// and to the bands imatla and imatua if the neighbour is updated too, and to
// the right-hand side imatra otherwise, with the action density ac2 and the
// direction step dd. In a sector (no FULCIR) waves leave through its edges,
// and on the host (model::kRecordAdddis) leakc1 holds the velocity they
// leave with there.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swflxd(model::Sweep& m, fortran::Io& io, const float* cad_, float* imatla_,
                         float* imatda_, float* imatua_, float* imatra_, const float* ac2_,
                         float dd, const bool* anybin_, float* leakc1_, const int* idcmin_,
                         const int* idcmax_, int isstop);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swflxd(model::Modules& m, fortran::Io& io, const float* cad_, float* imatla_, float* imatda_,
            float* imatua_, float* imatra_, const float* ac2_, float dd, const bool* anybin_,
            float* leakc1_, const int* idcmin_, const int* idcmax_, int isstop);

}  // namespace barracuda::swan
