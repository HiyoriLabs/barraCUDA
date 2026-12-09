#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SURF_ROUGH_ECMWF (SdsBabanin.f90, module SDSBABANIN): the friction
// velocity ust for wind speed u with the ECMWF drag formulation. The stress
// the waves support comes from the wind input s_in, extended with an f**-3
// tail to 10 Hz, and ust is found by bisection on the roughness length,
// starting from the ust passed in. A ust of 1E-10 or less is replaced by the
// drag of the wind speed alone. SWAN never sets the drag coefficient cd.
//
// In the sweep, WINDP1 always passes a ust of 1.E-15, so a device runs only
// that case; the other runs on the host only.

#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void surf_rough_ecmwf(model::Sweep& m, float u, float& ust, const float* s_in,
                                   const float* spcsig, const float* kwave, float& cd);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void surf_rough_ecmwf(model::Modules& m, float u, float& ust, const float* s_in,
                      const float* spcsig, const float* kwave, float& cd);

}  // namespace barracuda::swan
