#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INDBLE (ocpcre.ftn): reads a number, real or integer, given as a value or
// as naam=value, into r, and sets CHGVAL when it differs from rsta in single
// precision. Where no number stands, kont decides: 'REQ' reports it, 'RQI'
// reports it when r equals rsta, 'STA', 'REP' and 'NSKP' give r the default
// rsta, and 'UNC' leaves r as it is. Data of another type are reported,
// except with 'NSKP'.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void indble(model::Modules& m, fortran::Io& io, std::string_view naam, double& r,
            std::string_view kont, double rsta);

}  // namespace barracuda::swan
