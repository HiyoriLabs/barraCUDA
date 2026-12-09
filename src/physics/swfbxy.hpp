#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFBXY (SwanBraggScat.f90): the bottom spectrum at the wave number
// difference k - k' of each pair of directions, fbdxy(ida,id,is,ic), at every
// point of the computational grid, as SWFB makes it at one point, from fb
// (module SwanBraggScat) and the wave numbers at depth dep2, over a mud layer
// of thickness mudl2, or PMUD(1), with IMUD 1. Allocates fbdxy if it is not.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swfbxy(model::Modules& m, fortran::Io& io, const float* dep2_, const float* mudl2_,
            const float* spcsig_, const float* spcdir_);

}  // namespace barracuda::swan
