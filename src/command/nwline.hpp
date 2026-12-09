#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NWLINE (ocpcre.ftn): moves the command reader to the next command. Unless
// an unused keyword, number or string is waiting, it reads items with LEESEL
// until one is, and each time it passes the end of a line it writes a blank
// line to PRINT and starts the next. At the end of the file, with ITEST 10
// or more, it reports the file's name.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void nwline(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
