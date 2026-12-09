#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// UPCASE (ocpcre.ftn): changes the lower-case letters of charst to upper
// case.

#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void upcase(model::Modules& m, fortran::Io& io, std::span<char> charst);

}  // namespace barracuda::swan
