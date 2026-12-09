#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// AC2TST (swanser.ftn): prints the action densities ac2 at the test points
// xytst when ITEST is 100 or more and the test flag is set.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void ac2tst(model::Modules& m, fortran::Io& io, const int* xytst_, const float* ac2_,
            const int* kgrpnt_);

}  // namespace barracuda::swan
