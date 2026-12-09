#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INIT_CONSTANTS (m_constants.f90): the mathematical and physical constants
// of module M_CONSTANTS, which the XNL quadruplets read, from SWAN's PI,
// GRAV, PWIND and DEPMIN.

#include "model/modules.hpp"

namespace barracuda::swan {

void init_constants(model::Modules& m);

}  // namespace barracuda::swan
