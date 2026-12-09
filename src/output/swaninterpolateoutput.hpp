#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInterpolateOutput (SwanInterpolateOutput.ftn90): foutp (mip), the
// output quantity finp (nverts) of the unstructured grid interpolated
// linearly to the points (x, y) (mip), each from the vertices of the
// triangle that holds it, which it looks for among the cells around the
// point's closest vertex kvert (mip), as SwanFindPoint gives it. At that
// vertex itself foutp is the vertex's value. A vertex that an obstacle
// separates from the point gets no weight, and the others' weights are
// scaled to sum to one; where obstacles cut off all three, the weights are
// 0/0 and foutp is NaN. foutp is excval where kvert is negative, where the
// closest vertex or a vertex of the triangle is inactive, and where no cell
// around the closest vertex holds the point (with a warning). For the
// computational grid's own vertices (LCOMPGRD and mip NVERTSG) foutp is
// finp. SWOEXD calls it.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaninterpolateoutput(model::Modules& m, fortran::Io& io, float* foutp_, const float* x_,
                           const float* y_, const float* finp_, int mip, const int* kvert_,
                           float excval);

}  // namespace barracuda::swan
