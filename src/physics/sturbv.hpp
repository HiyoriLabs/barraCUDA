#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STURBV (swancom2.f): dissipation by turbulent viscosity after Tolman, ITURBV
// 1. Where the viscosity turbv2 at the current point is positive, the rate
// PTURBV(1) nu k sigma**2 / g (tanh kd - kd / cosh**2 kd), with kd capped at 30
// in tanh and cosh, goes into the diagonal imatda and, on the host
// (model::kRecordAdddis), into dissc1(:,:,6) in the directions of the sweep at
// the frequencies up to isstop, and with TESTFL its negative into plturb.
// sigma**2 is SIGPOW(:,2) of M_WCAP.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void sturbv(model::Sweep& m, fortran::Io& io, const float* turbv2_, const float* dep2_,
                         float* imatda_, const int* idcmin_, const int* idcmax_, int isstop,
                         const float* kwave_, float* dissc1_, float* plturb_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void sturbv(model::Modules& m, fortran::Io& io, const float* turbv2_, const float* dep2_,
            float* imatda_, const int* idcmin_, const int* idcmax_, int isstop, const float* kwave_,
            float* dissc1_, float* plturb_);

}  // namespace barracuda::swan
