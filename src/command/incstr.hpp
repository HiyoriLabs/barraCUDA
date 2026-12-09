#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INCSTR (ocpcre.ftn): reads a quoted string, given as a value or as
// naam=value, into c, reporting one longer than c, and sets CHGVAL when c
// then differs from csta. Where no string stands, kont decides: 'REQ'
// reports it, 'RQI' reports it when c equals csta, 'STA', 'REP' and 'NSKP'
// give c the default csta, and 'UNC' leaves c as it is. Data of another type
// are reported, except with 'NSKP'. LENCST becomes the length of the string.

#include <span>
#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void incstr(model::Modules& m, fortran::Io& io, std::string_view naam, std::span<char> c,
            std::string_view kont, std::string_view csta);

}  // namespace barracuda::swan
