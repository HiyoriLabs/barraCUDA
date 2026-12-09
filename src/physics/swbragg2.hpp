#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBRAGG2 (SwanBraggScat.f90): forward Bragg scattering as in SWBRAGG1, but
// from the bottom spectrum fbd(ida,id,is) of the current grid point that SWFB
// computed; redc0 only on the host (model::kRecordAdddis).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swbragg2(model::Sweep& m, fortran::Io& io, float* imatra_, const float* ac2_,
                           const float* dep2_, const float* kwave_, const float* cgo_,
                           const float* fbd_, const float* spcsig_, const int* idcmin_,
                           const int* idcmax_, int isstop, const float* ecos_, const float* esin_,
                           float* plbrag_, float* redc0_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swbragg2(model::Modules& m, fortran::Io& io, float* imatra_, const float* ac2_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* fbd_,
              const float* spcsig_, const int* idcmin_, const int* idcmax_, int isstop,
              const float* ecos_, const float* esin_, float* plbrag_, float* redc0_);

}  // namespace barracuda::swan
