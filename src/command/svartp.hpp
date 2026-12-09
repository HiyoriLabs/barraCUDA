#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SVARTP (swanpre2.ftn): reads the keyword of an output quantity and gives
// its number in OVKEYW, trying the last quantity first. The old names PPER,
// RPER, DTM, FWID and OUT give 12, 28, 31, 33 and 98, the default ZZZZ gives
// 999, and an unknown keyword is reported and gives 0.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void svartp(model::Modules& m, fortran::Io& io, int& ivtype);

}  // namespace barracuda::swan
