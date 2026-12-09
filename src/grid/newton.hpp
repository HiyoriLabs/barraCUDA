#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NEWTON (swanser.ftn): finds the computational coordinates of a point in a
// curvilinear grid by Newton iteration on the bilinear map of the grid's
// cells, starting from a guess.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void newton(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, int mxitnr, int& iter, float& xc, float& yc, bool& find);

}  // namespace barracuda::swan
