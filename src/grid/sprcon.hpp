#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPRCON (swanmain.ftn): checks that the corners and the centre of the
// computational grid, and the points of each output point set, lie on the
// bottom grid and in the computational grid.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sprcon(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, const int* kgrbnd_);

}  // namespace barracuda::swan
