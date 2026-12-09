#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWORDC (swanout1.ftn): for output request outi/outr, decides whether
// output is due at the current time (logact), advancing the request's next
// output time, and selects the quantities to compute: oqproc(ivtype) marks
// each one requested in ivtyp, or needed by one, voqr(ivtype) its column in
// the output point array, nvoqp the number of columns. bkc is raised to 1
// when quantities need the spectrum and to 2 when they also need the wave
// numbers. ourqt keeps the first output time in a parallel run.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swordc(model::Modules& m, fortran::Io& io, const int* outi_, double* outr_, const int* ivtyp_,
            std::string_view rtype, std::string_view psname, int& nvoqp, bool* oqproc_, int& bkc,
            int* voqr_, double& ourqt, bool& logact);

}  // namespace barracuda::swan
