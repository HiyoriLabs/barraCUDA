#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CGINIT (swanpre1.ftn): sets up the computational grid's arrays: numbers
// the valid points (SWDIM), traces the grid's outlines (CGBOUN), decomposes
// the domain (SWDECOMP), copies each subdomain's part of the global arrays,
// finds its extent and allocates AC2. It sets LOGCOM(6).

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void cginit(model::Modules& m, fortran::Io& io, bool* logcom_);

}  // namespace barracuda::swan
