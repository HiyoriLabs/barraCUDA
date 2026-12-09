#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INCTIM (ocpcre.ftn): reads a time, given as a value or as naam=value in the
// coding ioptim (see DTSTTI), into rv as seconds after 0:00 of the reference
// day (see DTRETI), and sets CHGVAL when it differs from rsta. Where no time
// stands, kont decides: 'REQ' reports it, 'RQI' reports it when rv equals
// rsta, 'STA', 'REP' and 'NSKP' give rv the default rsta, and 'UNC' leaves
// rv as it is.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void inctim(model::Modules& m, fortran::Io& io, int ioptim, std::string_view naam, double& rv,
            std::string_view kont, double rsta);

}  // namespace barracuda::swan
