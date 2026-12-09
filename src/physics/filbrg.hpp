#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FILBRG (SwanBraggScat.f90): adds the Bragg scattering term membrg of the
// current grid point, which SWBRAGG3 computed, to the right-hand side imatra
// and, on the host (model::kRecordAdddis), to redc0(:,:,3) in the directions
// of the sweep at the frequencies up to isstop, and with testfl puts it into
// plbrag at test point iptst.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void filbrg(model::Sweep& m, fortran::Io& io, float* imatra_, const int* idcmin_,
                         const int* idcmax_, int isstop, const float* membrg_, float* plbrag_,
                         float* redc0_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void filbrg(model::Modules& m, fortran::Io& io, float* imatra_, const int* idcmin_,
            const int* idcmax_, int isstop, const float* membrg_, float* plbrag_, float* redc0_);

}  // namespace barracuda::swan
