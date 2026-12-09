#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINIT (swanmain.ftn): prints the SWAN banner and sets the defaults of every
// module after OCPINI has read swaninit and opened the INPUT and PRINT files.
// inerr is OCPINI's error code; SWINIT returns early when it is positive.

#include "command/clock.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swinit(model::Modules& m, fortran::Io& io, const Clock& clock, int& inerr);

}  // namespace barracuda::swan
