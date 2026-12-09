#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INITVD (ocpcre.ftn): ININTV in double precision, reading with INDBLE.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void initvd(model::Modules& m, fortran::Io& io, std::string_view name, double& rvar,
            std::string_view kont, double rsta);

}  // namespace barracuda::swan
