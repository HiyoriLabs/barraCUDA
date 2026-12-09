#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BACKUP (swanpre1.ftn): reads the file name of the HOTFILE command and
// writes the action densities of the computational grid to it, as a SWAN
// standard spectral file (FREE) or in unformatted records (UNFORMATTED),
// for a later hotstart.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void backup(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const float* spcdir_, const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_);

}  // namespace barracuda::swan
