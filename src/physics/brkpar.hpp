#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BRKPAR (swancom2.ftn): the breaker parameter brcoef of the surf-breaking
// formulation ISURF selects (constant, bottom-slope dependent, kd dependent,
// slope and kd dependent, or switched by the spectral shape), and the number
// kteta of directional partitions, from the directional spread when IDISRF
// is 1. For other ISURF values SWAN leaves brcoef unset. iddlow, iddtop and
// fdir are unused.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void brkpar(model::Sweep& m, fortran::Io& io, float& brcoef, const float* ecos_,
                         const float* esin_, const float* ac2_, const float* spcsig_,
                         const float* dep2_, const float* botlv_, const float* rdx_,
                         const float* rdy_, const float* kwave_, int iddlow, int iddtop, float fdir,
                         float& kteta);
BARRACUDA_SWEEP_HOST(brkpar)

}  // namespace barracuda::swan
