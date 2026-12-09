#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// READXY (swanser.ftn): reads a pair of coordinates from the command file,
// the x named namx and the y named namy, with defaults xsta and ysta, and
// returns them relative to the offsets XOFFS and YOFFS, which the first pair
// read or given in the run sets. kont applies to x, as INDBLE takes it, and to
// y as well unless x was changed, when y is required.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void readxy(model::Modules& m, fortran::Io& io, std::string_view namx, std::string_view namy,
            float& xx, float& yy, std::string_view kont, float xsta, float ysta);

}  // namespace barracuda::swan
