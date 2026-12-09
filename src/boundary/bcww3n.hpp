#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BCWW3N (swanpre2.ftn): opens the WAVEWATCH III spectral file FILENM of
// BOUNDNEST3, formatted or not, reads its heading and locations into bspfil,
// and makes the boundary grid points through SWBCPT, closing the boundary
// unless it is OPEN. Each location takes the next of the NBSPEC boundary
// spectra.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void bcww3n(model::Modules& m, fortran::Io& io, std::string_view fbcnam, std::string_view bctype,
            model::Bspcdat& bspfil, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_,
            const int* xytst_, const int* kgrbnd_);

}  // namespace barracuda::swan
