#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// MKPATH (swanser.ftn): makes the directory path with mkdir. ierr is 0 when
// the command succeeded, and otherwise reports why: 1 when the command could
// not run, 2 when commands are not supported, and 3 when mkdir failed.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void mkpath(model::Modules& m, fortran::Io& io, std::string_view path, int& ierr);

}  // namespace barracuda::swan
