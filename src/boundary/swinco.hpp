#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINCO (swanmain.ftn): the default initial wave field of a nonstationary
// run (ICOND 1) in ac2. At each internal point of a structured grid, and at
// each internal, exception and ghost vertex of an unstructured one, it makes
// a JONSWAP spectrum (SSHAPE) of the significant wave height and peak period
// that the local wind (uniform, or the wind field in compda) gives over a
// fetch of the mean grid spacing, after Kahma and Calkoen (1992), limited by
// Pierson-Moskowitz, with a cos**2 spread about the wind's direction; where
// there is no wind, a small spectrum of 0.02 m and 2 s. Writes the fetch, and
// the parameters at the test points xytst, to PRTEST.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swinco(model::Modules& m, fortran::Io& io, float* ac2_, const float* compda_,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const float* spcdir_,
            const float* spcsig_, const int* xytst_);

}  // namespace barracuda::swan
