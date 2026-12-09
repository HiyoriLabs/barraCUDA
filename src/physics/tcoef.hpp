#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TCOEF (swancom4.ftn): the numerator r and denominator s of the triad
// transfer function for the interaction of wave p (w1, k1) with waves m
// (w2, k2) and p-m (w12, k12) at depth dep, in the formulation that
// PTRIAD(10) selects.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void tcoef(model::Modules& m, fortran::Io& io, float w1, float w2, float w12, float k1, float k2,
           float k12, float dep, float& r, float& s);

}  // namespace barracuda::swan
