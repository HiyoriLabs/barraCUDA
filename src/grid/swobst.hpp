#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOBST (swanser.ftn): marks in CROSS(ILINK,ICC) the obstacle crossed by
// the link from each wet grid point ICC to its neighbour in -x (ILINK 1)
// or -y (ILINK 2), the last obstacle in the list winning. CROSS is left
// unchanged for links that cross no obstacle.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swobst(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, int* cross_);

}  // namespace barracuda::swan
