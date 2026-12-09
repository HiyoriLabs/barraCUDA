#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANINTGRATSPC (SwanIntgratSpc.f90): a moment of the action density
// acloc(MDC,MSC) between the radian frequencies fmin and fmax, by the
// trapezoidal rule, with each direction weighted by ecs and a tail beyond
// the grid when fmax lies above it. itype selects the integrand:
// - 1: sigma**p;
// - 2: omega**p, with omega the absolute frequency in the ambient current
//   (uloc, vloc) and wpar the wave numbers;
// - 3 and 4: wpar**p, with wpar the wave numbers or the group velocities.
// Any other itype gives zero. For itype 1, a tail that would not converge
// is an error: -999 after the message.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD float swanintgratspc(model::Sweep& m, fortran::Io& io, float p, float fmin, float fmax,
                                  const float* spcsig, const float* theta, const float* wpar,
                                  const float* ecs, float uloc, float vloc, const float* acloc,
                                  int itype);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls,
// SSURF's through BARRACUDA_HOST_VIA_MODULES_VALUE, stay as they were. It runs
// the routine on the module state itself, copying no Sweep.
float swanintgratspc(model::Modules& m, fortran::Io& io, float p, float fmin, float fmax,
                     const float* spcsig, const float* theta, const float* wpar, const float* ecs,
                     float uloc, float vloc, const float* acloc, int itype);

}  // namespace barracuda::swan
