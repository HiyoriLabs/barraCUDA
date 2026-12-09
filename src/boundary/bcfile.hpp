#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BCFILE (swanpre2.ftn): opens the boundary file FILENM and reads its
// heading into bspfil: a TPAR file of parameters, or a SWAN spectral file,
// stationary or not, with its locations, frequencies, directions and
// quantities. A nesting file (bctype 'NEST') must have all of these, and its
// locations make the boundary grid points through SWBCPT. Each location
// takes the next of the NBSPEC boundary spectra.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void bcfile(model::Modules& m, fortran::Io& io, std::string_view fbcnam, std::string_view bctype,
            model::Bspcdat& bspfil, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_,
            const int* xytst_, const int* kgrbnd_, bool& donall);

}  // namespace barracuda::swan
