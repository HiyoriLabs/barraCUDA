#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FILNL3 (swancom4.f): adds the quadruplet source term memnl4 of the current
// grid point, which SWSNL3, SWSNL4 or SWSNL8 computed, to the equations of
// the directions idcmin to idcmax of each frequency up to isstop: a positive
// value goes into the right-hand side imatra and, on the host
// (model::kRecordAdddis), into redc0, any other, divided by the action
// density (at least 1E-18), is subtracted from the diagonal imatda and, on
// the host, added to redc1. With TESTFL memnl4 also goes into plnl4s at the
// test point.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void filnl3(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         float* imatra_, float* imatda_, const float* ac2_, const float* memnl4_,
                         float* plnl4s_, int isstop, float* redc0_, float* redc1_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void filnl3(model::Modules& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
            float* imatra_, float* imatda_, const float* ac2_, const float* memnl4_, float* plnl4s_,
            int isstop, float* redc0_, float* redc1_);

}  // namespace barracuda::swan
