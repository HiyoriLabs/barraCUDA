#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RDINIT (ocpcre.ftn): initialises the command reader, with no item read and
// the next LEESEL at the end of a line.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void rdinit(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
