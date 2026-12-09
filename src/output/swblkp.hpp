#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBLKP (swanout2.ftn): in a parallel run, writes this node's share of a
// block output request to the unformatted unit oqi(1): the oqi(3)
// quantities ivtyp, one record per point of the mxk by myk grid whose node,
// by ionod, is this one, and a second pass for a vector's y-component; the
// master gathers the nodes' files later. A unit of 0 has FOR open the
// request's file, and oqi(1) then holds its unit. voq (mxk*myk, *) holds
// the quantities at the columns voqr gives.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swblkp(model::Modules& m, fortran::Io& io, int* oqi_, const int* ivtyp_, int mxk, int myk,
            const int* voqr_, const float* voq_, const int* ionod_);

}  // namespace barracuda::swan
