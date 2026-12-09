#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WRSPEC (swanser.ftn): writes the 2-D spectrum acloc(mdc, msc) to unit nref
// in SWAN's standard spectrum format: ZERO when no density exceeds 1E-10,
// negative ones counting tenfold; otherwise FACTOR, the scale factor, and
// per frequency the directions' densities divided by it, as integers.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void wrspec(model::Modules& m, fortran::Io& io, int nref, const float* acloc_);

}  // namespace barracuda::swan
