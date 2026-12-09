#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INSAC (swancom1.ftn): the significant wave height hsacc2 and mean
// frequency sacc2 at the wet points of this subdomain's rows i1myc..i2myc,
// the starting values for the convergence check of SACCUR or SWSTPC.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void insac(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
           const float* dep2_, float* hsacc2_, float* sacc2_, const int* kgrpnt_, int i1myc,
           int i2myc);

}  // namespace barracuda::swan
