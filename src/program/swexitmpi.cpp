// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn, SUBROUTINE SWEXITMPI, serial text. Every
// statement of it is marked !MPI: the barrier, and MPI_ABORT when LEVERR is
// 4 or more or else MPI_FINALIZE.

#include "program/swexitmpi.hpp"

namespace barracuda::swan {

void swexitmpi() {}

}  // namespace barracuda::swan
