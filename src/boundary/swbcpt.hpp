#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBCPT (swanpre2.ftn): for one location of a nesting boundary file, finds
// the computational boundary points on the segment from the previous
// location, and appends them to the boundary grid points with the weights
// of the two locations' spectra. After the last location, it closes the
// boundary with the segment back to the first unless DONALL is set.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swbcpt(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, const int* xytst_, const int* kgrbnd_, float& xp2, float& yp2,
            int ibounc, int nbounc, bool& donall);

}  // namespace barracuda::swan
