#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanCreateEdges (SwanCreateEdges.ftn90) lists the faces of an unstructured
// grid, the edges of its cells, in KVERTF, each once, with the vertices of
// the first cell that has it, in that cell's order; NFACES counts them.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swancreateedges(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
