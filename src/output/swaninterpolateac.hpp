#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInterpolateAc (SwanInterpolateAc.ftn90): acintp (MDC, MSC), the action
// density ac2 (MDC, MSC, nverts) of the unstructured grid interpolated
// linearly to the point (x, y) from the vertices of the triangle that holds
// it, which it looks for among the cells around the closest vertex
// (SwanFindPoint). At that vertex itself acintp is the vertex's spectrum. A
// vertex that an obstacle separates from the point gets no weight, and the
// others' weights are scaled to sum to one; where obstacles cut off all
// three, the weights are 0/0 and acintp is NaN. excpt is true, and acintp
// zero, where the point lies outside the grid, or in no cell around that
// vertex (with a warning). SWOEXA and SWCMSP call it.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaninterpolateac(model::Modules& m, fortran::Io& io, float* acintp_, float x, float y,
                       const float* ac2_, bool& excpt);

}  // namespace barracuda::swan
