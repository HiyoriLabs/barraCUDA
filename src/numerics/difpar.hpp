#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DIFPAR (swancom5.ftn): the diffraction parameter DIFPARAM and its
// derivatives DIFPARDX and DIFPARDY at every grid point, from the
// square root of the wave energy smoothed INT(PDIFFR(2)) times, after
// Holthuijsen et al. (2003). Links blocked by an obstacle, cross, and dry
// points take no part.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void difpar(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const int* kgrpnt_, const float* dep2_, const int* cross_, const float* xcgrid_,
            const float* ycgrid_, const int* xytst_);

}  // namespace barracuda::swan
