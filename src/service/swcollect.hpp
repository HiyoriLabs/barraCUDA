#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCOLLECT (swanparll.ftn): collects the geographical array field of every
// parallel node into fieldgl over the global grid: an array of MXC*MYC values
// if full, else of MCGRD values.
//
// The reference build is serial, so a run never sets PARLL and SWCOLLECT
// copies field into fieldgl. The parallel branch, which gathers through
// SWGATHER, is not ported.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swcollect(model::Modules& m, fortran::Io& io, float* fieldgl_, const float* field_, bool full);

}  // namespace barracuda::swan
