#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCMSP (swanout2.ftn): the energy density spectrum at output location
// (xc, yc), interpolated from ac2 and scaled by ofac, into acloc: 2-D
// (|otype| = 2, mdc by msc) or 1-D (|otype| = 1: density, mean direction
// and directional spread per frequency, 3*msc values); of relative
// frequency for otype > 0, of absolute frequency for otype < 0 when there
// is a current (ux, uy). ierr is 1 when the location is off the grid or
// the interpolation gives exception values, 0 otherwise.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swcmsp(model::Modules& m, fortran::Io& io, int otype, float xc, float yc, const float* ac2_,
            float* acloc_, const float* spcsig_, float dep, const float* dep2_, float ux, float uy,
            const float* ecos_, const float* esin_, float ofac, const int* kgrpnt_,
            const bool* cross_, int& ierr);

}  // namespace barracuda::swan
