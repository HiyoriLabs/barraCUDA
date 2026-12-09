#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INMESH (swanser.ftn): whether a point lies inside the outline of the
// computational grid, by counting the crossings of the outline KGRBND above
// the point.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool inmesh(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, const int* kgrbnd_);

}  // namespace barracuda::swan
