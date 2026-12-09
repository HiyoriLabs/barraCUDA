#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPREP (swanmain.ftn): the preparations before a computation. It sets the
// transformation between user and computational coordinates, checks the
// input grids and the physics settings, chooses the number of sweeps, sets
// the units of true energy and the tail factors, checks the output point
// sets (SPRCON), finds where obstacles cross the grid, fills the boundary
// spectra (SSHAPE) and the list BGRIDP of boundary points, and allocates the
// arrays for diffraction and triads.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swprep(model::Modules& m, fortran::Io& io, float* bspecs_, int* bgridp_, int* cross_,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* kgrbnd_,
            const float* spcdir_, const float* spcsig_);

}  // namespace barracuda::swan
