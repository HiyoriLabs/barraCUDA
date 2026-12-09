#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CGBOUN (swanpre1.ftn): traces the outlines of the computational grid into
// KGRBND as (ix, iy) pairs, each outline ending with (0, 0), and removes wet
// points that are isolated or part of a 1-D configuration. For a 1-D grid it
// stores the two end points.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void cgboun(model::Modules& m, fortran::Io& io, int* kgrpnt_, int* kgrbnd_);

}  // namespace barracuda::swan
