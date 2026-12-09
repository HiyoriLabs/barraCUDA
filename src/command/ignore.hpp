#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// IGNORE (ocpcre.ftn): reads a keyword and, when it is string, which has no
// effect in this command, marks it USED. With no keyword waiting, the 'XXXX'
// it reads instead is marked USED too.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void ignore(model::Modules& m, fortran::Io& io, std::string_view string);

}  // namespace barracuda::swan
