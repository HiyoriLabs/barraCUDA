#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CVCHEK (swanser.ftn): checks that a curvilinear computational grid has no
// three points on a line and a consistent orientation, and sets CVLEFT from
// the orientation of the first complete cell.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void cvchek(model::Modules& m, fortran::Io& io, const int* kgrpnt_, const float* xcgrid_,
            const float* ycgrid_);

}  // namespace barracuda::swan
