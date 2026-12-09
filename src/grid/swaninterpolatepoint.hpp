#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInterpolatePoint (SwanInterpolatePoint.ftn90): foutp, the scalar finp
// (nverts) at the vertices of the unstructured grid interpolated linearly to
// the point (x, y) in the triangle that holds it, which it looks for among
// the cells around the closest vertex (SwanFindPoint). At that vertex itself
// foutp is the vertex's value. foutp is the exception value excval where the
// point lies outside the grid or in no cell around that vertex (each with a
// warning), and where the closest vertex, or a vertex of the triangle, holds
// excval; EQREAL counts NaN as excval there. SVALQI and SwanQCM call it.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaninterpolatepoint(model::Modules& m, fortran::Io& io, float& foutp, float x, float y,
                          const float* finp_, float excval);

}  // namespace barracuda::swan
