#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOMP (swancom1.ftn): the computation of one time step, or of a
// stationary run: the coefficients of the quadruplets and triads, the work
// arrays of the points, and the iterations, each a loop over the four sweeps
// of the grid calling SWOMPU at every point, followed by the wave-induced
// set-up and the stopping criterion. In a stationary run with GEN3 physics
// the first iteration is a first guess with the GEN2 wind input. solver
// holds the ports it computes with.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/solver.hpp"

namespace barracuda::swan {

void swcomp(model::Modules& m, fortran::Io& io, const Solver& solver, const float* ac1_,
            float* ac2_, float* compda_, const float* spcdir_, const float* spcsig_,
            const int* xytst_, int it, const int* kgrpnt_, const float* xcgrid_,
            const float* ycgrid_, const int* cross_);

}  // namespace barracuda::swan
