#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BUGFIX (ocpmix.ftn): appends the letter fixabc of a bug-fix release to the
// version VERTXT, after its last nonblank character.

#include "model/modules.hpp"

namespace barracuda::swan {

void bugfix(model::Modules& m, char fixabc);

}  // namespace barracuda::swan
