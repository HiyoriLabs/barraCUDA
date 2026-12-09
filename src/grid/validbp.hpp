#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// VALIDBP (swanpre1.ftn): whether boundary point (ix, iy) of the
// computational grid is valid, that is not isolated, not on a 1-D line and
// not part of a 1-D connection. wnp returns its number of wet neighbours.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool validbp(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_, int& wnp);

}  // namespace barracuda::swan
