#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSHAPE (swanser.ftn): the spectrum at a boundary point from its
// parameters SPPARM (Hs, peak or mean period, direction, spread): a
// Pierson-Moskowitz, JONSWAP, single-bin, Gaussian or TMA frequency shape
// fshapl, iterated to the mean period when fshapl is negative, times a
// cos**m directional distribution with the spread as dshapl says.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sshape(model::Modules& m, fortran::Io& io, float* acloc_, const float* spcsig_,
            const float* spcdir_, int fshapl, int dshapl);

}  // namespace barracuda::swan
