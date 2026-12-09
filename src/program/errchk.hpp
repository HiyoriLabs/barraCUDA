#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ERRCHK (swanmain.ftn): checks the combination of the physical processes
// and numerical options a run activates. It chooses the propagation scheme,
// changes settings that cannot go together, and reports through MSGERR.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void errchk(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
