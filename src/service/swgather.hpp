#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWGATHER (swanparll.ftn): gathers iilen values of type itype (SWINT or
// SWREAL) at iiptr from every parallel node into the iolen values at ioptr
// on the master.
//
// The reference build is serial, so the MPI calls are compiled out: SWGATHER
// leaves the values as they were, whether PARLL is set or not. With PARLL
// set, the master checks that the counts it would gather fit, and stops the
// run when they do not.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swgather(model::Modules& m, fortran::Io& io, void* ioptr, int iolen, void* iiptr, int iilen,
              int itype);

}  // namespace barracuda::swan
