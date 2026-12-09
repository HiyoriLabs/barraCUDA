#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWACC (swanser.ftn): the infinity norms of the stopping criterion of the
// iterations by the change of the action density (PNUMS(21) 2). Over the
// bins of the sweep at grid point KCGRD(1), the frequencies 1 to isstop and,
// for each, the directions idcmin to idcmax, acnrms(1) rises to the largest
// change |ac2 - ac2old| and acnrms(2) to the largest |ac2| that exceed them.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swacc(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* ac2old_,
           float* acnrms_, int isstop, const int* idcmin_, const int* idcmax_);
BARRACUDA_SWEEP_HOST(swacc)

}  // namespace barracuda::swan
