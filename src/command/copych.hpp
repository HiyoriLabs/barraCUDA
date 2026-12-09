#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// COPYCH (ocpmix.ftn): copies string into the first lenarr integers of
// iarray, four 7-bit characters to an integer, when move is 'T', or copies
// them back into string when move is 'F'. A lenarr above 360 is reported and
// becomes 360. ierr becomes 803 when a character above 127 is copied (as
// '?'), and 802 when the characters do not fit in string and are not all
// blank; otherwise it is left as it is. Another move is reported.

#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void copych(model::Modules& m, fortran::Io& io, std::span<char> string, char move,
            std::span<int> iarray, int& lenarr, int& ierr);

}  // namespace barracuda::swan
