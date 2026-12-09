#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PUTKAR (ocpcre.ftn): stores karr at position jkar of ltext, makes jkar the
// string length LENCST, and advances jkar.

#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void putkar(model::Modules& m, fortran::Io& io, std::span<char> ltext, char karr, int& jkar);

}  // namespace barracuda::swan
