#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWEXCHG (swanparll.ftn): exchanges the values of field in the overlap of
// the subdomain with its neighbours, listed in IBLKAD, through SWSENDNB and
// SWRECVNB, which send and receive ilen values of type itype (SWINT or
// SWREAL) at iptr to and from node idest or isource.
//
// The reference build is serial, so the MPI calls are compiled out:
// SWSENDNB and SWRECVNB do nothing, and SWEXCHG returns at once unless
// PARLL is set. With it set, SWEXCHG copies the values it would send into
// its work array and the work array into the points it would receive.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swexchg(model::Modules& m, fortran::Io& io, float* field_, const int* kgrpnt_);

void swsendnb(model::Modules& m, fortran::Io& io, void* iptr, int ilen, int itype, int idest,
              int itag);

void swrecvnb(model::Modules& m, fortran::Io& io, void* iptr, int ilen, int itype, int isource,
              int itag);

}  // namespace barracuda::swan
