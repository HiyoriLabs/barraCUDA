#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INKEYW (ocpcre.ftn): reads a keyword into KEYWRD, reading the next item
// unless an unused keyword is waiting. Where data stand instead, it reports
// them and reads on. With no keyword, kont 'STA' or 'NSKP' gives KEYWRD the
// first eight characters of csta; otherwise the end of the command gives a
// blank KEYWRD, and the end of the file 'STOP' and an error.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void inkeyw(model::Modules& m, fortran::Io& io, std::string_view kont, std::string_view csta);

}  // namespace barracuda::swan
