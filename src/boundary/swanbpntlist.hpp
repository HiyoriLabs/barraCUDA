#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanBpntlist (SwanBpntlist.ftn90) lists the boundary vertices of an
// unstructured grid, polygon by polygon, for SWBOUN. It starts at the
// boundary vertex nearest the origin and walks round the boundary from face
// to face, numbering the polygon of each vertex it reaches in its attribute
// BPOL; once a polygon is closed, the next starts at a boundary face not yet
// walked (an island). NBPOL counts the polygons, NBPT(j) the vertices of
// polygon j and BLIST(:,j) lists them in order; the first polygon, through
// the first vertex, is normally the outer boundary. BLIST is allocated only
// if it is not already, and otherwise reused as it is. Then it appends output
// curves to the output point sets: BOUNDARY along the first polygon, and
// B<marker> through the vertices of each boundary marker (VMARK) below
// EXCMARK, taken from the first polygon with that marker. A walk that cannot
// be completed, as when the boundary markers disagree with the grid's faces,
// stops with an error, and with the walk's state at ITEST 30.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanbpntlist(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
