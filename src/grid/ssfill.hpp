#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSFILL (swanpre1.ftn): fills the spectral grid: the logarithmically
// spaced frequencies SPCSIG with their powers in SIGPOW, and the directions
// SPCDIR with their cosines, sines and products. On a regular grid it turns
// a direction lying along a grid line by 2.E-6 rad.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void ssfill(model::Modules& m, fortran::Io& io, float* spcsig_, float* spcdir_);

}  // namespace barracuda::swan
