#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WINDP3 (swancom3.ftn): limits the action density at point KCGRD(1) for
// the first- and second-generation wind input. Over the directions
// idcmin..idcmax of the sweep, for each frequency up to isstop, it lowers the
// action of a growing bin (groww) to its limit alimw, and raises that of a
// bin not growing to it.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void windp3(model::Sweep& m, fortran::Io& io, int isstop, const float* alimw_,
                         float* ac2_, const bool* groww_, const int* idcmin_, const int* idcmax_);
BARRACUDA_SWEEP_HOST(windp3)

}  // namespace barracuda::swan
