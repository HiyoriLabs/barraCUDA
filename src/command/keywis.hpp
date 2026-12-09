#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// KEYWIS (ocpcre.ftn): whether the current keyword KEYWRD matches string,
// whose blanks match any character. A matched keyword item becomes USED.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool keywis(model::Modules& m, fortran::Io& io, std::string_view string);

}  // namespace barracuda::swan
