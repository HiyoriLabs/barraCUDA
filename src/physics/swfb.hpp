#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFB (SwanBraggScat.f90): the bottom spectrum of the current grid point at
// the wave number difference k - k' of each pair of directions,
// fbd(ida,id,is), by bilinear interpolation of fb in the wave number space of
// mkbx by mkby points at intervals of dkbx and dkby (module SwanBraggScat).
// Only the frequencies with kd < 5 and the differences longer than
// k / pbrag(2) get a value; fbd is zero elsewhere, and everywhere when no
// value of fb at the current point exceeds 1E-6.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swfb(model::Modules& m, fortran::Io& io, float* fbd_, const float* dep2_, const float* kwave_,
          const float* ecos_, const float* esin_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with the FB that the CUDA
// backend gives the sweep (model/sweep_arrays.hpp).
__device__ void swfb(model::Sweep& m, fortran::Io& io, float* fbd_, const float* dep2_,
                     const float* kwave_, const float* ecos_, const float* esin_);
#endif

}  // namespace barracuda::swan
