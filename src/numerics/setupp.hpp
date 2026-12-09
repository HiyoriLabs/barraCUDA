#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SETUPP (swancom1.ftn): the wave-induced setup. It integrates the radiation
// stresses over the spectrum in every wet point, then integrates the setup
// along the grid lines in one-dimensional mode, or takes the wave forces from
// the stress gradients and solves for the setup with SETUP2D otherwise. With
// LSETUP 1 it shifts the setup to PSETUP(2) in the deepest point. It adds the
// setup to the depth, and floods dry points that a wet neighbour's water
// level reaches. SETPDA holds the forces, the stresses and SETUP2D's work
// arrays.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void setupp(model::Modules& m, fortran::Io& io, const int* kgrpnt_, int mstpda, float* setpda_,
            const float* ac2_, float* dep2_, const float* depsav_, float* setup2_,
            const float* xcgrid_, const float* ycgrid_, const float* spcsig_, const float* spcdir_);

}  // namespace barracuda::swan
