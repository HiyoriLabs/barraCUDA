#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOPR (swanser.ftn): copies the length reals of arr1 to arr2.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swcopr(model::Modules& m, fortran::Io& io, const float* arr1_, float* arr2_, int length);

}  // namespace barracuda::swan
