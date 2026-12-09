#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanBndStruc (SwanBndStruc.f90): the boundary of a structured
// computational grid as output curves: one per side, BOUND_01 to BOUND_04
// counterclockwise from the side iy = 1, and BOUNDARY along the whole
// boundary, leaving out the points with exception coordinates.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanbndstruc(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_);

}  // namespace barracuda::swan
