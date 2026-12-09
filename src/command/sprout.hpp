#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPROUT (swanpre2.ftn): reads an output command: a set of output locations
// (SWREPS) or an output request (SWREOQ), and rejects SITES and LINE, which
// SWAN no longer has. FOUND becomes true when the keyword was one of them.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sprout(model::Modules& m, fortran::Io& io, bool& found, const float* botlev_,
            const float* watlev_);

}  // namespace barracuda::swan
