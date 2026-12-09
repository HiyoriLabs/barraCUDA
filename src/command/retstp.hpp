#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RETSTP (swanpre2.ftn): reads the test points of the TEST command, as grid
// indices or coordinates, into XYTST and the output point set 'TESTPNTS',
// then opens the files of the source terms in the test points (PAR, S1D,
// S2D) and writes their heading.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void retstp(model::Modules& m, fortran::Io& io, int lxytst, int* xytst_, const int* kgrpnt_,
            const int* kgrbnd_, const float* xcgrid_, const float* ycgrid_, const float* spcsig_,
            const float* spcdir_);

}  // namespace barracuda::swan
