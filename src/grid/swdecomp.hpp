#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDECOMP (swanparll.ftn): allocates the block administration and records
// the global computational grid's MXC, MYC and MCGRD; in a parallel run it
// also partitions the grid and reduces MXC, MYC and MCGRD to the subdomain.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swdecomp(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
