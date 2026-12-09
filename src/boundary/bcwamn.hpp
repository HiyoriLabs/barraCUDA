#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BCWAMN (swanpre2.ftn): opens the WAM nesting files of BOUNDNEST2, whose
// list file is FILENM, reads the first one's heading and locations into
// bspfil, and makes the boundary grid points on the segments between
// neighbouring locations. Each location takes the next of the NBSPEC
// boundary spectra.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void bcwamn(model::Modules& m, fortran::Io& io, std::string_view fbcnam, std::string_view bctype,
            model::Bspcdat& bspfil, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_,
            const int* xytst_);

}  // namespace barracuda::swan
