#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RESCALE (swancom1.ftn): removes negative action densities from the sector
// idcmin..idcmax of each frequency up to isstop at the current point,
// rescaling the rest to keep the sector's total. nrscal counts the negative
// values found.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void rescale(model::Sweep& m, fortran::Io& io, float* ac2_, int isstop,
                          const int* idcmin_, const int* idcmax_, int* nrscal_);
BARRACUDA_SWEEP_HOST(rescale)

}  // namespace barracuda::swan
