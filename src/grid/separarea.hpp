#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SEPARAREA (swanpre1.ftn): the direction idir (1 to 4) in which to continue
// tracing a grid outline from point (ix, iy) where it touches another part of
// the outline diagonally. idir is unchanged when no case applies.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void separarea(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_, int& idir);

}  // namespace barracuda::swan
