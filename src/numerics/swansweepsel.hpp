#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanSweepSel (SwanSweepSel.ftn90): at a vertex of an unstructured grid,
// the spectral bins that propagate into it through one of its cells in the
// current sweep: those whose velocity (cax, cay) at the vertex lies between
// the cell's two upwave faces, that is, has no negative component in the
// contravariant base rdx, rdy. Without a current (ICUR 0) every frequency
// takes the directions of the first. It sets anybin; for each frequency the
// sector of directions idcmin to idcmax, which wraps below 1 round the full
// circle (FULCIR), and is 9 to -9 where there is none; for each direction
// from iddlow to iddtop the frequencies iscmin to iscmax, or 0 to 0 where
// there are none (1 to 1 for the other directions); and the ranges iddlow to
// iddtop (idtot bins, at least three with a current, at most MDC) and isslow
// to isstop (istot bins, up to at least frequency min(4, MSC) with a
// current). spcsig is not used. On a device, one lane of the warp selects the
// bins for all of them.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swansweepsel(model::Sweep& m, fortran::Io& io, int* idcmin_, int* idcmax_,
                               bool* anybin_, int* iscmin_, int* iscmax_, int& iddlow, int& iddtop,
                               int& idtot, int& isslow, int& isstop, int& istot, const float* cax_,
                               const float* cay_, const float* rdx_, const float* rdy_,
                               const float* spcsig_);
BARRACUDA_SWEEP_HOST(swansweepsel)

}  // namespace barracuda::swan
