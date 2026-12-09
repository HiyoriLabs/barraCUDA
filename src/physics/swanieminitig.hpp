#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMINITIG (SwanIEM.ftn90, module SwanIEM): sets up the second COMPUTE,
// of the infragravity waves. SPCSIG gets NTF frequencies 2 pi DFIEM apart,
// or, with SFLOG, logarithmic ones from 2 pi DFIEM to the lowest short-wave
// frequency; AC2 the infragravity action densities of EBIG, which keeps a
// copy; SIGPOW the powers of the new frequencies. The incoming boundary
// points are dropped, and the action densities zeroed on the west, south and
// north boundaries.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanieminitig(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
