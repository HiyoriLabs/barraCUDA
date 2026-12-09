#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// REFIXY (swanser.ftn): reads a pair of coordinates from unit NDS and
// returns them relative to the offsets XOFFS and YOFFS, which the first pair
// read or given in the run sets. IERR is 0, or -1 at the end of the file, or
// -2 after a read error.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void refixy(model::Modules& m, fortran::Io& io, int nds, float& xx, float& yy, int& ierr);

}  // namespace barracuda::swan
