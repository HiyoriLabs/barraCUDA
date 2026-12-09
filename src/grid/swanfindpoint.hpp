#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanFindPoint (SwanFindPoint.ftn90) gives kvert, the vertex of the
// unstructured grid closest to the point (x, y), or -1 where it finds none.
// A point outside the grid's bounding box gets -1. A point inside the mesh
// (SwanPointinMesh) gets the closest of all vertices. Any other point gets
// the nearer end of the first boundary face that passes within 1% of the
// face's length of it, the point lying no further than that beyond either
// end, or -1. Where the mesh has no boundary face, or no vertex lies closer
// than 1e20 to a point inside it (a NaN distance), kvert keeps the caller's
// value, as gfortran leaves an INTENT(OUT) integer it does not set.
//
// SwanPointinMesh (SwanPointinMesh.ftn90) is whether the point (x, y) lies
// inside the mesh: whether a vertical line up from it crosses the boundary
// faces an odd number of times. SWBOUN calls it too.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanfindpoint(model::Modules& m, fortran::Io& io, float x, float y, int& kvert);

bool swanpointinmesh(model::Modules& m, fortran::Io& io, float x, float y);

}  // namespace barracuda::swan
