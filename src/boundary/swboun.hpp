#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBOUN (swanpre2.ftn): reads the rest of a BOUNDARY command. BOUND SHAPE
// sets the shape of parametric boundary spectra; BOUNDNEST1 NEST reads the
// heading of a nesting file (BCFILE), and BOUNDNEST2 and 3 those of WAM and
// WAVEWATCH III files; BOUNDSPEC chooses the boundary points along a SIDE or
// a SEGMENT of the grid, then gives them a CONSTANT spectrum, parametric or
// from a file, or spectra that VARY along the boundary. The first call finds
// the grid's boundary: SwanBndStruc on a regular grid, SwanBpntlist's
// polygons on an unstructured one. The boundary points are appended to
// FBGP, the spectra to FBS and the files to FBNDFIL.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swboun(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, const int* xytst_, const int* kgrbnd_);

}  // namespace barracuda::swan
