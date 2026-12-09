#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NUMSTR (swanser.ftn): ival written with format form when it is not INAN,
// otherwise rval when it is not RNAN, otherwise blanks. It needs neither the
// module state nor a unit, since its WRITE is to an internal file.

#include <string_view>

#include "fortran/character.hpp"

namespace barracuda::swan {

fortran::Character<20> numstr(int ival, float rval, std::string_view form);

}  // namespace barracuda::swan
