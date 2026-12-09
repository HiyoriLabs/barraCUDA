#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The work of ComputeBackend's start_iteration and stopping_criterion on the
// host, on SWCOMP's arrays in c: the CPU backend's, and that of the CUDA
// backend's serial mode, which keeps the arrays on the host between its
// sweeps.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::swan {

void start_iteration_on_host(const model::Modules& m, const Computation& c);
float stopping_criterion_on_host(model::Modules& m, fortran::Io& io, const Computation& c,
                                 StoppingCriterion criterion);

}  // namespace barracuda::swan
