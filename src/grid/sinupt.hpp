#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINUPT (swanmain.ftn): reports an error when the point (xp, yp) of the set
// of output locations psname lies outside the bottom grid or outside the
// computational grid.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sinupt(model::Modules& m, fortran::Io& io, std::string_view psname, float xp, float yp,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* kgrbnd_);

}  // namespace barracuda::swan
