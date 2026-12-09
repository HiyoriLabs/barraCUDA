#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINITMPI (swanparll.ftn): joins the parallel application. The serial
// build has no MPI: it sets the error level, the trace level and the node
// numbers of a run on one node.

#include "model/modules.hpp"

namespace barracuda::swan {

void swinitmpi(model::Modules& m);

}  // namespace barracuda::swan
