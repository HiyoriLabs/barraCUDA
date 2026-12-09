#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPRSET (swancom1.ftn): prints on PRINTF all the settings of the run: the
// grid, the propagation and source term flags, the spectral bins, the
// physical constants, wind, tail, accuracy and drying parameters, the
// numerical schemes and solver, and the parameters of each process that is
// on. SWCOMP calls it in the first iteration when ITEST is at least 1.
// spcsig (MSC) holds the relative frequencies and spcdir (MDC, 6) the
// spectral directions with their sines and cosines.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swprset(model::Modules& m, fortran::Io& io, const float* spcsig_, const float* spcdir_);

}  // namespace barracuda::swan
