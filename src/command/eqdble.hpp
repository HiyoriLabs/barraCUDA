#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// EQDBLE (ocpmix.ftn): whether dble1 and dble2 are equal, as the double
// precision comparison has it, so a NaN equals nothing.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

bool eqdble(model::Modules& m, fortran::Io& io, double dble1, double dble2);

}  // namespace barracuda::swan
