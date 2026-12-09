#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWMTLB (swancom1.ftn): the share m1..m2 of the loop range n1..n2 that the
// calling thread takes. The reference build has no OpenMP, so its one thread
// takes the whole range.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swmtlb(model::Modules& m, fortran::Io& io, int n1, int n2, int& m1, int& m2);

}  // namespace barracuda::swan
