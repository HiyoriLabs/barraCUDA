#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOMP's start of an iteration, point by point, for the backends
// (ComputeBackend::start_iteration): it zeroes what each iteration
// accumulates. Every step is a store, so the points may go in any order.

#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::swan {

// The start of an iteration at grid point ip, for ip from 1 to MCGRD: the
// output quantities and the source terms that the sweeps keep, within
// I1GRD to I2GRD, and at TEST level 30 the counters of the limiter and the
// rescaling.
BARRACUDA_HD void start_iteration(const model::Swcomm3& c3, int itest, const Computation& c,
                                  int ip);

}  // namespace barracuda::swan
