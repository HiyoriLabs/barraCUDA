#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBIPM (swancom4.ftn): De Wit's biphase BPHTMP for the triads, averaged
// over space into BIPHAS. The window is PTRIAD(9) peak wave lengths, the
// wave length of the mean wave number of the spectral peaks in the boundary
// points; it is clipped to the grid, or to the subdomain without its halo.
// On an unstructured mesh BIPHAS is BPHTMP, unfiltered.
//
// SWAN declares HSIBC INTEGER, but SWCOMP passes the REAL column
// COMPDA(1,JHSIBC), so SWBIPM reads the bits of each REAL as an INTEGER: a
// point is a boundary point when its REAL is above zero or a NaN without the
// sign bit. Callers pass those bits.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swbipm(model::Modules& m, fortran::Io& io, float* biphas_, const float* dep2_,
            const int* hsibc_);

}  // namespace barracuda::swan
