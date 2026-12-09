#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GETKAR (ocpcre.ftn): puts the next character of the command file in KAR.
// With KARNR 0 it first reads a new line into KAART and echoes it to PRINT.
// Past the end of the line KAR is ';'; at the end of the file KAR is '@' and
// ELTYPE is 'EOF'.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void getkar(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
