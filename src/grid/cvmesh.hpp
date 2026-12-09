#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CVMESH (swanser.ftn): finds the computational coordinates of a point in a
// curvilinear grid, counting from 0: by Newton iteration from the first grid
// point, then from around the nearest wet point if the point is inside the
// grid's outline, or else on the outline itself. A point outside the grid or
// in a cell whose corner is dry gets -99.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void cvmesh(model::Modules& m, fortran::Io& io, float xp, float yp, float& xc, float& yc,
            const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_, const int* kgrbnd_);

}  // namespace barracuda::swan
