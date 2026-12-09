#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTTIWR (ocpmix.ftn): the time timesc, seconds after 0:00 of the reference
// day, as the first 18 characters of the string DTTIST writes for the
// coding iopt.

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

fortran::Character<18> dttiwr(model::Modules& m, fortran::Io& io, int iopt, double timesc);

}  // namespace barracuda::swan
