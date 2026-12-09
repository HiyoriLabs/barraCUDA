#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWGEOM (swancom5.ftn): the coefficients rdx and rdy that turn the
// differences of a quantity between the stencil's central point and its two
// upwind neighbours into its derivatives in x and y, for sweep swpdir. On a
// spherical grid it also fills the cosines of latitude in coslat.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swgeom(model::Sweep& m, fortran::Io& io, float* rdx_, float* rdy_,
                         const float* xcgrid_, const float* ycgrid_, int swpdir);
BARRACUDA_SWEEP_HOST(swgeom)

}  // namespace barracuda::swan
