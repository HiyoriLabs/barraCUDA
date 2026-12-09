#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLMT1 (swancom1.ftn): solves the directional system of each frequency at
// the current point when currents shift the frequencies explicitly. Bins of
// frequencies 1..isstop in directions iddlow..iddtop that anyblk marks as
// blocked are first reduced to the equation N = 0. Each system is
// tridiagonal over idcmin..idcmax, or over the whole circle, with its corner
// coefficients, when idcmin exceeds idcmax; it is solved by forward
// elimination and back substitution, writing the solution to ac2. Pivots
// smaller than 1E-20 in magnitude are replaced by 1E-20 of the same sign.
// Clears imatra and imatda afterwards.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void solmt1(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         float* ac2_, float* imatra_, float* imatda_, float* imatua_,
                         float* imatla_, int isstop, const bool* anyblk_, int iddlow, int iddtop);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void solmt1(model::Modules& m, fortran::Io& io, const int* idcmin_, const int* idcmax_, float* ac2_,
            float* imatra_, float* imatda_, float* imatua_, float* imatla_, int isstop,
            const bool* anyblk_, int iddlow, int iddtop);

}  // namespace barracuda::swan
