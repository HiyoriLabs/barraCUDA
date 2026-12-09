#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SBLKPT (swanout2.ftn): writes one block of output, the mxk by myk values
// of oqvals, to unit nref. The values are first divided by dfac, in place,
// unless dfac is within 0.001 of 1. ipd 1 prints the block with a heading
// (string, the quantity's name, and qunit, its unit) and the grid's indices,
// in columns of at most 151 points; otherwise the values are written with
// FLT_BLOCK, all at once for idla 4, else row by row from the first row
// (idla 3) or the last.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sblkpt(model::Modules& m, fortran::Io& io, int ipd, int nref, float dfac,
            std::string_view psname, std::string_view qunit, int mxk, int myk, int idla,
            std::string_view string, float* oqvals_);

}  // namespace barracuda::swan
