#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EQCSTR (ocpcre.ftn): whether str1 starts with str2, ignoring case.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool eqcstr(model::Modules& m, fortran::Io& io, std::string_view str1, std::string_view str2);

}  // namespace barracuda::swan
