#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREPS (swanpre2.ftn): reads the output location commands FRAME, GROUP
// (SUBGRID), CURVE, POINTS, RAY, ISOLINE and NGRID, appending the point set
// to FOPS. FOUND becomes true when the keyword was one of them.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swreps(model::Modules& m, fortran::Io& io, bool& found, const float* botlev_,
            const float* watlev_);

}  // namespace barracuda::swan
