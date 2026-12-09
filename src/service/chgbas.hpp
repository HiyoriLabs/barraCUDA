#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CHGBAS (swanser.ftn): transforms the function y1 on the basis x1 into y2
// on the basis x2, conserving its integral over each cell. A positive period
// makes the basis periodic, as for directions.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void chgbas(model::Modules& m, fortran::Io& io, const float* x1_, const float* x2_, float period,
            const float* y1_, float* y2_, int n1, int n2, int itest, int prtest);

}  // namespace barracuda::swan
