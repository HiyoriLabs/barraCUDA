#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RESPEC (swanmain.ftn): reads one boundary spectrum from a boundary file,
// 1-D (energy, mean direction and spreading per frequency) or 2-D, and
// transforms it to SWAN's directions and frequencies as action density.

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void respec(model::Modules& m, fortran::Io& io, const fortran::Character<4>& btype, int ndsd,
            const int* bfiled_, bool unform, int dorder, const float* spcsig_, const float* spcdir_,
            const float* bspfrq_, const float* bspdir_, float* lspec_, float ufac, int& ierr);

}  // namespace barracuda::swan
