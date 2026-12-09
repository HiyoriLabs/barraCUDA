#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBRAGG1 (SwanBraggScat.f90): forward Bragg scattering after Ardhuin and
// Herbers (2002), Eqs. (2.48) and (2.49), in the directions of the sweep at
// the frequencies up to isstop with kd < 5, from the bottom spectrum fbdxy of
// the current grid point (module SwanBraggScat) that SWFBXY computed. The
// term goes into the right-hand side imatra and, on the host
// (model::kRecordAdddis), into redc0(:,:,3), and with testfl into plbrag at
// test point iptst.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swbragg1(model::Modules& m, fortran::Io& io, float* imatra_, const float* ac2_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* spcsig_,
              const int* idcmin_, const int* idcmax_, int isstop, const float* ecos_,
              const float* esin_, float* plbrag_, float* redc0_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with the FBDXY that the CUDA
// backend gives the sweep (model/sweep_arrays.hpp).
__device__ void swbragg1(model::Sweep& m, fortran::Io& io, float* imatra_, const float* ac2_,
                         const float* dep2_, const float* kwave_, const float* cgo_,
                         const float* spcsig_, const int* idcmin_, const int* idcmax_, int isstop,
                         const float* ecos_, const float* esin_, float* plbrag_, float* redc0_);
#endif

}  // namespace barracuda::swan
