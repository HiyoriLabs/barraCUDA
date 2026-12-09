#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINBTG (swanmain.ftn): whether the point (xp, yp) lies on a regular bottom
// grid, with a tolerance of 1% of the grid's dimensions; always true for
// other bottom grids.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool sinbtg(model::Modules& m, fortran::Io& io, float xp, float yp);

}  // namespace barracuda::swan
