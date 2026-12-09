#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BOUNPT (swanpre2.ftn): whether grid point (ix, iy) is a wet point on the
// boundary of the computational grid or next to a dry point, where a
// boundary condition can be applied.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool bounpt(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_);

}  // namespace barracuda::swan
