#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FRABRE (swancom2.ftn): the fraction qbloc of breaking waves, from the total
// energy etot, the maximum wave height hm and the number kteta of directional
// partitions.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void frabre(model::Sweep& m, fortran::Io& io, float hm, float etot, float& qbloc,
                         float kteta);
BARRACUDA_SWEEP_HOST(frabre)

}  // namespace barracuda::swan
