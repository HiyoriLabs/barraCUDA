#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWEXITMPI (swanparll.ftn): exits the parallel application. The serial
// build has no MPI, and it does nothing.

namespace barracuda::swan {

void swexitmpi();

}  // namespace barracuda::swan
