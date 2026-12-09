#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWMAIN (swanmain.ftn): runs SWAN on the commands of its input file. It
// reads the commands up to each COMPUTE, prepares and checks the run, steps
// through time computing the wave field and carrying out the output
// requests, and at STOP closes the files and frees the arrays. clock is the
// wall clock that SWINIT reads at the start of the run, and solver holds the
// ports that SWCOMP computes with.

#include "command/clock.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/solver.hpp"

namespace barracuda::swan {

void swmain(model::Modules& m, fortran::Io& io, const Clock& clock, const Solver& solver);

}  // namespace barracuda::swan
