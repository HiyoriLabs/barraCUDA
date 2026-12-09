#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOPI (swanser.ftn): copies the length integers of iarr1 to iarr2.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swcopi(model::Modules& m, fortran::Io& io, const int* iarr1_, int* iarr2_, int length);

}  // namespace barracuda::swan
