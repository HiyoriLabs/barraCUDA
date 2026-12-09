#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREDUCE (swanparll.ftn): global reduction of ilen values of type itype
// (SWINT or SWREAL) with operation ityprd across the parallel nodes, through
// SWREDUCI for integers and SWREDUCR for reals. iptr points to the first
// value, of either type.
//
// The reference build is serial, so the MPI calls are compiled out: SWREDUCE
// returns at once unless PARLL is set, and SWREDUCI and SWREDUCR are left
// copying their never-defined work array into the values.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swreduce(model::Modules& m, fortran::Io& io, void* iptr, int ilen, int itype, int ityprd);

void swreduci(model::Modules& m, fortran::Io& io, int* iarr_, int ilen, int ityprd);

void swreducr(model::Modules& m, fortran::Io& io, float* arr_, int ilen, int ityprd);

}  // namespace barracuda::swan
