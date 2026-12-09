#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPREDT (swancom5.ftn): a first estimate of the action density ac2 at the
// centre of the stencil, for the first iteration of a stationary run, from
// CAX dN/dx + CAY dN/dy = 0 solved explicitly with the two upwind points of
// sweep swpdir, reduced by the obstacle transmission factors obredf. The
// bins are those of anybin between idcmin and idcmax, up to frequency
// isstop; on a curvilinear grid, every bin of the sweep's quadrant.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "numerics/sproxy.hpp"

namespace barracuda::swan {

BARRACUDA_HD void spredt(model::Sweep& m, fortran::Io& io, int swpdir, float* ac2_,
                         const float* cax_, const float* cay_, const int* idcmin_,
                         const int* idcmax_, int isstop, const bool* anybin_, const float* xcgrid_,
                         const float* ycgrid_, const float* rdx_, const float* rdy_,
                         const float* obredf_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax,
                                                                  const StencilVelocities& cay));
BARRACUDA_SWEEP_HOST(spredt)

}  // namespace barracuda::swan
