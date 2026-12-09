#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FLFILE (swanmain.ftn): updates the nonstationary input field igr1 (with
// its second component igr2 for a vector, else igr2 0) for the time TIMCO.
// While TIMCO is past the field's time IFLTIM, the field of the next time
// is read with INAR2D into arr (and arr2), and interpolated onto the
// computational grid into COMPDA column jx3 (and jy3), rotated by the
// angle whose cosine and sine are cosfc and sinfc. The field at TIMCO,
// interpolated in time between columns jx2 and jx3 (and jy2 and jy3),
// then replaces column jx2 (and jy2), after the old one is copied to
// column jx1 (and jy1) when it is past column 1. ierr returns 0.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void flfile(model::Modules& m, fortran::Io& io, int igr1, int igr2, float* arr, float* arr2,
            int jx1, int jx2, int jx3, int jy1, int jy2, int jy3, float cosfc, float sinfc,
            float* compda_, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_,
            int& ierr);

}  // namespace barracuda::swan
