#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SETUP2D (swancom1.ftn): solves the 2-D Poisson equation for the
// wave-induced setup in general coordinates, with the wave forces WFRCX and
// WFRCY on its right-hand side, by SOR. AMAT, RHS and JCTA are work arrays:
// the matrix, the right-hand side and the contravariant base vectors times
// the Jacobian. CSETUP says whether the solver converged.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void setup2d(model::Modules& m, fortran::Io& io, float* setup_, const float* xcgrid_,
             const float* ycgrid_, const float* wfrcx_, const float* wfrcy_, const int* kgrpnt_,
             const float* depth_, float* amat_, float* rhs_, float* jcta_);

}  // namespace barracuda::swan
