#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RANGE4 (swancom4.ftn): the direction range wwint(13..14) over which the
// quadruplet work arrays are filled. For IQUAD 1 and 2 it is the sweep's
// directions iddlow..iddtop widened by the larger direction offset of the
// interaction; otherwise the full circle 1..MDC so widened. It reports to
// PRINTF if the ranges exceed the bounds FAC4WW set.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void range4(model::Sweep& m, fortran::Io& io, int* wwint_, int iddlow, int iddtop);
BARRACUDA_SWEEP_HOST(range4)

}  // namespace barracuda::swan
