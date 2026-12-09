#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FILSIN (SdsBabanin.f90): adds the wind input memsin of the current grid
// point, which SWIND0_NRL and SWIND_DBYB stored there, to the right-hand
// side imatra and, on the host (model::kRecordAdddis), to genc0 in the
// directions of the sweep up to isstop where anywnd is set, or in all of
// them with ZIEGER. Under ice of fraction aiceloc it is scaled by
// 1 - aiceloc (1 - ICEWIND). With TESTFL it also goes into plwnds at the
// test point.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void filsin(model::Sweep& m, fortran::Io& io, const float* memsin_, const int* idcmin_,
                         const int* idcmax_, float* imatra_, const bool* anywnd_, float* plwnds_,
                         int isstop, float* genc0_, float aiceloc);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void filsin(model::Modules& m, fortran::Io& io, const float* memsin_, const int* idcmin_,
            const int* idcmax_, float* imatra_, const bool* anywnd_, float* plwnds_, int isstop,
            float* genc0_, float aiceloc);

}  // namespace barracuda::swan
