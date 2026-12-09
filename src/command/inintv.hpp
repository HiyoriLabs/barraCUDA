#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ININTV (ocpcre.ftn): reads a time interval into rvar with INREAL. When the
// value is changed, a unit keyword may follow: DAY, HR or MIN, or SEC, the
// default; rvar is in seconds.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void inintv(model::Modules& m, fortran::Io& io, std::string_view name, float& rvar,
            std::string_view kont, float rsta);

}  // namespace barracuda::swan
