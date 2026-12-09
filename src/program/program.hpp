#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PROGRAM SWAN (swanprog.ftn): runs SWAN in the working directory on its
// command file INPUT, as swan.exe does, and returns the process exit status:
// n after STOP n, and 0 after a normal end or any other STOP. A STOP writes
// gfortran's note on the floating-point exceptions signalling and its STOP
// line on standard error first. clock is the wall clock the run reads once,
// for the date and time of the run, and solver holds the ports that SWCOMP
// computes with. The caller destroys io afterwards, which closes the units
// still open, as gfortran's runtime does at exit.

#include "command/clock.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/solver.hpp"

namespace barracuda::swan {

int program(model::Modules& m, fortran::Io& io, const Clock& clock, const Solver& solver);

}  // namespace barracuda::swan
