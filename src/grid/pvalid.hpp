#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PVALID (swanpre1.ftn): whether grid point (ix, iy) lies inside the
// computational grid and is wet, that is KGRPNT(ix, iy) > 1.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool pvalid(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_);

}  // namespace barracuda::swan
