#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSYNC (swanparll.ftn): synchronises the parallel processes. Without MPI
// it only traces itself.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swsync(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
