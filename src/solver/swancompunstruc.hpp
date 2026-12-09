#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCompUnstruc (SwanCompUnstruc.ftn90): the computation of one time step,
// or of a stationary run, on an unstructured grid, the counterpart of SWCOMP.
// Each iteration clears the tags of the cells of the active vertices, tags
// those of the dry vertices, whose action density is zero, and runs NSWEEP
// sweeps (one after the first three iterations on a full circle), each over
// the vertices front by front in SwanVertlist's FLIST order, through the
// backend's sweep_vertices, which runs swanvertex (solver/swanvertex.hpp) at
// each. An iteration ends with the statistics of TEST level 30, the stopping
// criterion of SwanConvAccur, SwanConvStopc or the infinity norms of SWACC,
// and the accuracy on PRINT. In a stationary run with GEN3 wind input the
// first iteration is a first guess with the GEN2 wind input.
//
// solver's backend is started as SWCOMP starts it, and keeps the work arrays
// of the vertices; the CUDA backend refuses an unstructured grid there. Its
// snapshots, if set, receive the vertices of each sweep in visit order and
// the accuracy of each iteration.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/solver.hpp"

namespace barracuda::swan {

void swancompunstruc(model::Modules& m, fortran::Io& io, const Solver& solver, float* ac2_,
                     const float* ac1_, float* compda_, const float* spcsig_, const float* spcdir_,
                     const int* xytst_, const int* cross_, int it);

}  // namespace barracuda::swan
