#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIPOL (swanout1.ftn): the field finp, given at the computational grid
// points, interpolated bilinearly to the mip output points (xc, yc), in
// computational grid coordinates. Points off the grid, next to a dry grid
// point, or left with too little weight once land corners and corners
// behind an obstacle (cross) drop out, get excval.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swipol(model::Modules& m, fortran::Io& io, const float* finp_, float excval, const float* xc_,
            const float* yc_, int mip, const bool* cross_, float* foutp_, const int* kgrpnt_,
            const float* dep2_);

}  // namespace barracuda::swan
