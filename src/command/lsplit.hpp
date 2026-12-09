#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// LSPLIT (ocpmix.ftn): splits reline, a line read from a file, into the
// items of datitm, as many as it holds. Blanks, tabs and commas separate
// items, two commas enclose an empty one, and an item that starts with a
// quote runs to the next quote. More items than datitm holds are reported.

#include <span>
#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

// datitm is DATITM(NUMITM), each item a CHARACTER(LEN=*) string.
void lsplit(model::Modules& m, fortran::Io& io, std::string_view reline,
            std::span<const std::span<char>> datitm);

}  // namespace barracuda::swan
