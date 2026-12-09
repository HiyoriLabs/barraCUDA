#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RBFILE (swanmain.ftn): brings the spectra of one boundary file up to the
// computation's time TIMCO. While TIMCO lies past the last time read, the
// spectra move to the first time level and the next ones are read: TPAR
// parameters through SSHAPE, the other files through RESPEC, opening the
// next file of a series at the end of one. Then each spectrum at TIMCO is
// interpolated between the two time levels into BSPECS(*,*,*,1). bfiled,
// bsploc, bspdir and bspfrq are the file's BSPCDAT components.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void rbfile(model::Modules& m, fortran::Io& io, const float* spcsig_, const float* spcdir_,
            int* bfiled_, int* bsploc_, float* bspdir_, float* bspfrq_, float* bspecs_,
            const int* xytst_);

}  // namespace barracuda::swan
