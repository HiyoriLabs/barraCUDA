#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SREDEP (swanpre1.ftn): reads the rest of a READINP command: the quantity,
// its factor and how its file is to be read (see REPARM), then reads the
// field, both components of a vector, on its input grid into its array in
// M_GENARR (the coordinates of a curvilinear grid into XCGRID and YCGRID),
// and marks it read in LEDS. lwindr becomes 2 for a wind field, and IWIND
// lwindm. logcom(3) is set for a bottom and logcom(4) for coordinates.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sredep(model::Modules& m, fortran::Io& io, int& lwindr, int lwindm, bool* logcom_);

}  // namespace barracuda::swan
