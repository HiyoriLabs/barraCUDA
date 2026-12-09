#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLPRE (swancom1.ftn): prepares the matrix of the current point before it
// is solved. Adds the under-relaxation term PNUMS(30) in the sweep's bins of
// a stationary run, makes the rows of inactive bins identities that keep
// their action density, copies the point's spectrum to ac2old and writes
// test output.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void solpre(model::Sweep& m, fortran::Io& io, const float* ac2_, float* ac2old_,
                         float* imatra_, float* imatla_, float* imatda_, float* imatua_,
                         float* imat5l_, float* imat6u_, const int* idcmin_, const int* idcmax_,
                         const bool* anybin_, int idtot, int istot, int iddlow, int iddtop,
                         int isstop, const float* spcsig_);
BARRACUDA_SWEEP_HOST(solpre)

}  // namespace barracuda::swan
