#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanPrepComp (SwanPrepComp.ftn90) prepares an unstructured grid for the
// computation: frees KVERTC and KVERTF, which GRIDOBJECT replaces, gives the
// ghost and exception vertices a boundary condition, and the first time
// finds the faces each obstacle crosses with SwanFindObstacles
// (SwanFindObstacles.ftn90), which only it calls, into CROSS.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanprepcomp(model::Modules& m, fortran::Io& io, int* cross_);

void swanfindobstacles(model::Modules& m, fortran::Io& io, int* cross_);

}  // namespace barracuda::swan
