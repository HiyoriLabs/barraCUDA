#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INREAL (ocpcre.ftn): INDBLE for a single-precision r and default rsta.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void inreal(model::Modules& m, fortran::Io& io, std::string_view naam, float& r,
            std::string_view kont, float rsta);

}  // namespace barracuda::swan
