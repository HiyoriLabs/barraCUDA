#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSSI (swancom5.ftn): propagation in frequency space, implicit, as matrix
// coefficients. For the directions iddlow to iddtop that have frequencies to
// update (iscmin above 0), and for their frequencies iscmin to iscmax, the
// main diagonal imatda gains the flux through both faces of the bin, with
// the velocities cas. The flux from a neighbouring frequency goes to the
// lower band imat5l or the upper band imat6u if that bin is updated in this
// sweep too (anybin), and to the right-hand side imatra otherwise, with the
// action density ac2. The scheme blends central (CSS, PNUMS(7), 0) and
// upwind (1) differences. Waves leave through the lowest and the highest
// frequency. On the host (model::kRecordAdddis), trac0 and trac1 gain the
// terms too.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void strssi(model::Sweep& m, fortran::Io& io, const float* spcsig_, const float* cas_,
                         float* imat5l_, float* imatda_, float* imat6u_, const bool* anybin_,
                         float* imatra_, const float* ac2_, const int* iscmin_, const int* iscmax_,
                         int iddlow, int iddtop, float* trac0_, float* trac1_);
BARRACUDA_SWEEP_HOST(strssi)

}  // namespace barracuda::swan
