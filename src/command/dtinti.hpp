#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTINTI (ocpmix.ftn): the inverse of DTTIME. Splits timesc, seconds after
// 0:00 of the reference day REFDAY, into inttim (year, month, day, hour,
// minute, second).

#include <span>

#include "model/modules.hpp"

namespace barracuda::swan {

void dtinti(const model::Modules& m, double timesc, std::span<int, 6> inttim);

}  // namespace barracuda::swan
