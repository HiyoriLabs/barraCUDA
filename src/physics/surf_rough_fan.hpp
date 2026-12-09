#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SURF_ROUGH_FAN (SdsBabanin.f90, module SDSBABANIN): the friction velocity
// ust and drag coefficient cd of Fan et al. (2012) for wind speed u, with a
// Charnock coefficient that depends on the wave age at the peak-input
// frequency fpi. SWAN's routine uses no module state and does no I/O, so
// the port takes only SWAN's arguments.

#include "mathlib/hd.hpp"

namespace barracuda::swan {

BARRACUDA_HD void surf_rough_fan(float fpi, float u, float& ust, float& cd);

}  // namespace barracuda::swan
