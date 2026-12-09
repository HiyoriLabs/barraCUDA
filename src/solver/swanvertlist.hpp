#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVertlist (SwanVertlist.ftn90) orders the vertices of an unstructured
// grid for each of its NSWEEP sweeps, once per COMPUTE. VLIST holds them by
// increasing distance along the sweep's direction, the first sweep's along
// ASORT, the user's, wave or wind direction, or the mean wind direction of a
// varying wind. The reference takes SWAN's graph levels (switch.pl without
// -fixfront): walking VLIST, a vertex's level is one more than the highest
// level of the first upwave neighbour (VU(1)) of each of its cells that came
// before it; FLIST holds the vertices level by level, each level in VLIST's
// order, with FPTR pointing to the start of each and NFRONT counting them.
// FLIST is the order SwanCompUnstruc visits the vertices in
// (docs/parity-evidence.md, experiment 6).

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanvertlist(model::Modules& m, fortran::Io& io, float* compda_);

}  // namespace barracuda::swan
