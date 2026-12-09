#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTTIST (ocpids.ftn): writes the time dttime (year, month, day, hour,
// minute, second) into timstr, in the coding iopt gives (see DTSTTI), with
// zeros for the blanks. The codings with a two-digit year cut dttime's year
// to those two digits. A wrong option is reported.

#include <span>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void dttist(model::Modules& m, fortran::Io& io, int iopt, fortran::Character<24>& timstr,
            std::span<int, 6> dttime);

}  // namespace barracuda::swan
