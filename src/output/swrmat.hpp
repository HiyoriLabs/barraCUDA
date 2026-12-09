#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWRMAT (swanout2.ftn): writes the mrows by ncols matrix rdata, named
// matnam, to unit ioutma as one array of a binary MATLAB (level 5) file,
// opened for direct access with records of 4 bytes, from record irec on:
// the file's header first when irec is 1, and irec is left after the
// array. Values equal to dumval are written as NaN, unless dumval is 0.
// idla 1 takes the rows from the last.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swrmat(model::Modules& m, fortran::Io& io, int mrows, int ncols, std::string_view matnam,
            const float* rdata_, int ioutma, int& irec, int idla, float dumval);

}  // namespace barracuda::swan
