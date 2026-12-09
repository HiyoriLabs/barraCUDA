#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREAD (swanpre1.ftn): reads the commands of the command file, from INPUTF
// on, until COMPUTE, STOP or the end of the file, and sets up the run from
// them: the project, the run's modes, the grids and their input, the
// physics and numerics, the boundary and initial conditions, and the tests.
// The output commands go to SPROUT. comput becomes 'COMP' at COMPUTE, and at
// STOP 'STOP' after a computation or 'NOCO' before any.

#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swread(model::Modules& m, fortran::Io& io, std::span<char> comput);

}  // namespace barracuda::swan
