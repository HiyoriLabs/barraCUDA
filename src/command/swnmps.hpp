#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWNMPS (swanpre2.ftn): reads the name of a set of output locations into
// psname, 'BOTTGRID' by default, and finds the set: pstype becomes its type
// and mip its number of points, and ALPQ the direction of a FRAME or
// HOTFILE grid (0 for the others). An unknown set is reported and gives
// pstype ' ', mip 0 and ierr 1.

#include <span>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swnmps(model::Modules& m, fortran::Io& io, std::span<char> psname,
            fortran::Character<1>& pstype, int& mip, int& ierr);

}  // namespace barracuda::swan
