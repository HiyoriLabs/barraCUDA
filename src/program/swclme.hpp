#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCLME (swanmain.ftn): cleans memory at the end of a run. It frees the
// module arrays a run allocates, deletes the five linked lists of output
// point sets, output requests and boundary data, and clears their flags.

#include "model/modules.hpp"

namespace barracuda::swan {

void swclme(model::Modules& m);

}  // namespace barracuda::swan
