#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDIM (swanpre1.ftn): numbers the computational grid points whose
// coordinates and bottom depth are valid into KGRPNT, shifts a curvilinear
// grid to the offset of its first valid point, checks the grid's
// orientation and finds its extent.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swdim(model::Modules& m, fortran::Io& io, int* kgrpnt_, const float* depth_, float* xcgrid_,
           float* ycgrid_);

}  // namespace barracuda::swan
