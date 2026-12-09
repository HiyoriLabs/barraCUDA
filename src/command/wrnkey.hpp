#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WRNKEY (ocpcre.ftn): reports KEYWRD as an illegal keyword and marks the
// item USED.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void wrnkey(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
