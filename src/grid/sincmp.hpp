#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINCMP (swanmain.ftn): whether the point (xp, yp) lies in the
// computational grid, with a tolerance of 1% of a regular grid's dimensions
// or of a curvilinear grid's mesh; in a parallel run, also when it lies in
// the subdomain's bounding box.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool sincmp(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, const int* kgrbnd_);

}  // namespace barracuda::swan
