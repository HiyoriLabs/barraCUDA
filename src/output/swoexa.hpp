#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXA (swanout1.ftn): the output quantities that need the action density
// spectrum (wave heights, periods, directions, spreads, wave lengths,
// steepness, energy transport, peakedness, BFI, partitions) at the mip output
// locations (xc, yc), into the columns voqr of voq(mip, *) that oqproc
// selects; exception values for locations that are dry or off the grid. With
// bkc = 1 only the quantities that need no wave number are computed. acloc
// keeps the last spectrum interpolated; wk, cg, ne and ned the last wave
// numbers and group velocities KSCIP1 computed.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoexa(model::Modules& m, fortran::Io& io, const bool* oqproc_, int bkc, int mip,
            const float* xc_, const float* yc_, const int* voqr_, float* voq_, const float* ac2_,
            float* acloc_, const float* spcsig_, float* wk_, float* cg_, const float* spcdir_,
            float* ne_, float* ned_, const int* kgrpnt_, const float* depxy_, const bool* cross_);

}  // namespace barracuda::swan
