#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// HSOBND (swanser.ftn): compares the significant wave height computed from
// the spectra at the boundary with the one given there, and reports the
// points where they differ by more than HSRERR.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void hsobnd(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const float* hsibc_, const int* kgrpnt_);

}  // namespace barracuda::swan
