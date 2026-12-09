#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TCROSS (swanser.ftn): whether the link from grid point 1 to grid point 2
// crosses the obstacle side from corner 3 to corner 4, and if it does,
// whether point 1 lies on the side.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD bool tcross(model::Sweep& m, fortran::Io& io, float x1, float x2, float x3, float x4,
                         float y1, float y2, float y3, float y4, bool& x1onobst);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device. It runs the routine on the
// module state itself, copying no Sweep.
bool tcross(model::Modules& m, fortran::Io& io, float x1, float x2, float x3, float x4, float y1,
            float y2, float y3, float y4, bool& x1onobst);

namespace detail {
// The host's count of TCROSS's entries for STRACE, which the CUDA backend
// shares when it replays the traces of the device's TCROSS
// (backend/cuda/ring.hpp), as SWAN has one TCROSS.
int& tcross_entries();
}  // namespace detail

}  // namespace barracuda::swan
