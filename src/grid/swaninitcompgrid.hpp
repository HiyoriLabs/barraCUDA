#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanInitCompGrid (SwanInitCompGrid.ftn90) sets the computational grid up
// on an unstructured grid once SWREAD has read it: checks it with
// SwanCheckGrid, which only it calls, allocates AC2 at its vertices and sizes
// the arrays of a regular grid, KGRPNT and KGRBND, to nothing. SwanCheckGrid
// (SwanCheckGrid.ftn90) warns of interior vertices with fewer than four cells
// around them, of vertices with more than ten, and from TEST level 100 of
// angles over 143 degrees, and notes a grid of acute triangles only.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaninitcompgrid(model::Modules& m, fortran::Io& io, bool* logcom_);

void swancheckgrid(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
