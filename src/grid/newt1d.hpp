#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NEWT1D (swanser.ftn): finds the computational x coordinate of a point on a
// 1-D grid, on the first step between two wet grid points onto which the
// point projects.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void newt1d(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, float& xc, float& yc, bool& find);

}  // namespace barracuda::swan
