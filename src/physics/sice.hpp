#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SICE (swancom2.f): dissipation by sea ice. The spatial decay rate KI(f) of
// the wave amplitude by the method IICE (3 R19, 4 D15, 5 M18, 6 R21B with the
// coefficients PSICE), times 2 cg(:,1) and the ice fraction aiceloc, goes into
// the diagonal imatda and, on the host (model::kRecordAdddis), into
// dissc1(:,:,8) in the directions of the sweep at the frequencies up to isstop,
// and with TESTFL its negative into plice. Nothing happens unless aiceloc is
// positive.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void sice(model::Sweep& m, fortran::Io& io, float* imatda_, const int* idcmin_,
                       const int* idcmax_, int isstop, float* dissc1_, float* plice_, float aiceloc,
                       float hiceloc, const float* spcsig_, const float* cg_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void sice(model::Modules& m, fortran::Io& io, float* imatda_, const int* idcmin_,
          const int* idcmax_, int isstop, float* dissc1_, float* plice_, float aiceloc,
          float hiceloc, const float* spcsig_, const float* cg_);

}  // namespace barracuda::swan
