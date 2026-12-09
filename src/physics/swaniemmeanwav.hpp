#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMMEANWAV (SwanIEM.ftn90, module SwanIEM): the significant wave height
// HS in each grid point from AC2, tail not included, and the offshore spectrum
// E0 of the surfbeat model: the variance density of the last boundary point
// (HSIBC above 0), moved to NF frequencies FREQ that are 2 pi DFIEM apart
// from SPCSIG(1) to SPCSIG(MSC) and taken to energy density.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swaniemmeanwav(model::Modules& m, fortran::Io& io, const float* ac2_, const float* hsibc_,
                    const float* spcsig_, const int* kgrpnt_, float* hs_);

}  // namespace barracuda::swan
