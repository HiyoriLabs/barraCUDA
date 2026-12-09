#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The ports SWCOMP computes with. bcuda and the tests supply them through
// PROGRAM SWAN and SWMAIN.

#include "solver/compute_backend.hpp"
#include "solver/snapshots.hpp"

namespace barracuda::swan {

struct Solver {
    // Runs SWOMPU at the points of each sweep.
    ComputeBackend* backend = nullptr;
    // Receives the state after each sweep and iteration, if set.
    Snapshots* snapshots = nullptr;
};

}  // namespace barracuda::swan
