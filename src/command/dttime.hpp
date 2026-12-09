#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTTIME (ocpmix.ftn): the time inttim (year, month, day, hour, minute,
// second) in seconds after 0:00 of the reference day. The first call makes
// inttim's day the reference day, REFDAY. A month above 12 is reported on
// PRINT, and the months before it then add no days.

#include <span>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

float dttime(model::Modules& m, fortran::Io& io, std::span<const int, 6> inttim);

}  // namespace barracuda::swan
