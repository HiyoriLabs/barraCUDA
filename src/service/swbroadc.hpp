#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBROADC (swanparll.ftn): broadcasts ilen values of type itype (SWINT or
// SWREAL) from the master to the other parallel nodes. iptr points to the
// first value, of either type.
//
// The reference build is serial, so the MPI calls are compiled out: SWBROADC
// returns without touching the values, whether PARLL is set or not.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swbroadc(model::Modules& m, fortran::Io& io, void* iptr, int ilen, int itype);

}  // namespace barracuda::swan
