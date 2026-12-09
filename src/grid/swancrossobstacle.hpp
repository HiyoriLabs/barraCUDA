#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCrossObstacle (SwanCrossObstacle.ftn90): whether the segment from
// (xv(1), yv(1)) to (xv(2), yv(2)) crosses the obstacle's side from
// (xobs(1), yobs(1)) to (xobs(2), yobs(2)). SwanFindObstacles calls it, and
// SWTRCF on an unstructured grid.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD bool swancrossobstacle(model::Sweep& m, fortran::Io& io, const float* xv_,
                                    const float* yv_, const float* xobs_, const float* yobs_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device. It runs the routine on the
// module state itself, copying no Sweep.
bool swancrossobstacle(model::Modules& m, fortran::Io& io, const float* xv_, const float* yv_,
                       const float* xobs_, const float* yobs_);

namespace detail {
// The host's count of SwanCrossObstacle's entries for STRACE, which the CUDA
// backend shares when it replays the traces of the device's
// SwanCrossObstacle (backend/cuda/ring.hpp), as SWAN has one.
int& swancrossobstacle_entries();
}  // namespace detail

}  // namespace barracuda::swan
