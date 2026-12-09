#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ININTG (ocpcre.ftn): reads an integer, given as a value or as naam=value,
// into iv, and sets CHGVAL when it differs from ista. Where no integer
// stands, kont decides: 'REQ' reports it, 'RQI' reports it when iv equals
// ista, 'STA', 'REP' and 'NSKP' give iv the default ista, and 'UNC' leaves iv
// as it is. Data of another type are reported, except with 'NSKP'.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void inintg(model::Modules& m, fortran::Io& io, std::string_view naam, int& iv,
            std::string_view kont, int ista);

}  // namespace barracuda::swan
