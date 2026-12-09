#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TXPBLA (swanser.ftn): the positions of the first and last characters of
// text that are neither blanks nor tabs. A text of blanks gives if_ = LEN+1
// and il = 1.

#include <string_view>

namespace barracuda::swan {

void txpbla(std::string_view text, int& if_, int& il);

}  // namespace barracuda::swan
