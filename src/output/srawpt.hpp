#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SRAWPT (swanout2.ftn): writes the wave partitions of the mxk by myk
// points to unit nref, in the format of a SWAN partitioned data file (the
// extension .RAW): a line with the point's position, depth, wind and
// current, then one with the total sea's height, period, wave length,
// direction and spreading, then one per partition. Points where Hsig,
// RTpeak or Dir has its exception value are left out. voq (mxk*myk, *)
// holds the quantities at the columns voqr gives.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void srawpt(model::Modules& m, fortran::Io& io, int nref, const int* voqr_, const float* voq_,
            int mxk, int myk);

}  // namespace barracuda::swan
