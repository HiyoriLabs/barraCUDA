#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBRAGG3 (SwanBraggScat.f90): forward Bragg scattering as in SWBRAGG2, but
// in every direction at every frequency, into membrg(:,:,kcgrd(1)), which is
// zero at the frequencies with kd of 5 or more. FILBRG adds it to the
// equations of each sweep.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swbragg3(model::Sweep& m, fortran::Io& io, float* membrg_, const float* ac2_,
                           const float* dep2_, const float* kwave_, const float* cgo_,
                           const float* fbd_, const float* spcsig_, const float* ecos_,
                           const float* esin_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swbragg3(model::Modules& m, fortran::Io& io, float* membrg_, const float* ac2_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* fbd_,
              const float* spcsig_, const float* ecos_, const float* esin_);

}  // namespace barracuda::swan
