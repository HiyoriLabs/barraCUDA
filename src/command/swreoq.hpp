#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREOQ (swanpre2.ftn): reads the output request commands BLOCK, TABLE,
// SPECOUT and NESTOUT, appending the request to FORQ, and rejects PLOT,
// which SWAN no longer has. FOUND becomes true when the keyword was one of
// them.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swreoq(model::Modules& m, fortran::Io& io, bool& found);

}  // namespace barracuda::swan
