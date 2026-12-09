#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMNCALC (SwanIEM.ftn90, module SwanIEM): picks the short-wave
// components of the offshore spectrum E0 that the surfbeat model pairs. The
// energy threshold rises from 1% of the maximum of E0 in steps of 1% until
// the components above it make at most NMAX pairs and it has reached E_TRSH.
// The components go to IWT (frequency) and ITT (direction), and their number
// per frequency, where not zero, to ISS.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaniemncalc(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
