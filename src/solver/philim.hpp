#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PHILIM (swancom1.ftn): limits the change of the action density at the
// current point between two iterations to a fraction PNUMS(20) of the
// Phillips equilibrium level. Decreases are limited only where the fraction
// of breaking waves qb_loc is below PNUMS(28). Each limited bin adds one to
// nflim and lowers islmin to its frequency index.

#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void philim(model::Sweep& m, float* ac2_, const float* ac2old_, const float* cgo_,
                         const float* kwave_, const float* spcsig_, const bool* anybin_,
                         int* islmin_, int* nflim_, float qb_loc);
BARRACUDA_SWEEP_HOST(philim)

}  // namespace barracuda::swan
