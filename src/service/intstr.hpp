#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INTSTR (swanser.ftn): the decimal digits of ival, written list-directed.
// It needs neither the module state nor a unit, since its WRITE is to an
// internal file. Like SWAN's, it takes ival by reference and leaves it zero.

#include "fortran/character.hpp"

namespace barracuda::swan {

fortran::Character<20> intstr(int& ival);

}  // namespace barracuda::swan
