#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSIP (swancom1.ftn): solves the penta-diagonal spectral system at the
// current point, when frequency shifts are implicit, by Stone's strongly
// implicit procedure. It factors the matrix incompletely into L and U with
// the sparsity of the matrix, over the sector idcmin..idcmax of each
// frequency 1..isstop (the whole circle when idcmin exceeds idcmax, with the
// corner coefficients only when the sector is 1..mdc), then corrects ac2 by
// forward and backward substitution until the 2-norm of the residual is at
// most reps times that of the right-hand side (but no less than 1000 undflw
// times it) or undflw squared, or maxit iterations have passed. If it does
// not converge, or the residual's squared norm exceeds 1E8, it restores ac2
// from ac2old and counts the point in inocnv. iamout chooses how much to
// report on the iterations. Clears imatda and imatra afterwards.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swsip(model::Sweep& m, fortran::Io& io, float* ac2_, float* imatda_,
                        float* imatra_, const float* imatla_, const float* imatua_,
                        const float* imat5l_, const float* imat6u_, const float* ac2old_,
                        float reps, int maxit, int iamout, int& inocnv, int iddlow, int iddtop,
                        int isstop, const int* idcmin_, const int* idcmax_);
BARRACUDA_SWEEP_HOST(swsip)

}  // namespace barracuda::swan
