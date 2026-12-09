#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXF (swanout1.ftn): the wave-driven force (quantity 20, two columns
// from voqr(20)) at the mip output locations (xc, yc) of a structured grid,
// from the gradients of the action densities ac2 (MDC, MSC, MCGRD) and of
// the depth dep2 over the grid cell around each location, rotated to the
// user's axes; the exception value where the location or a corner of its
// cell is dry, outside the grid, without waves or (in a parallel run) in
// another node's subdomain. wk, cg, ne and ned (MSC) are KSCIP1's work
// arrays; hs is the significant wave height at the grid points.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoexf(model::Modules& m, fortran::Io& io, int mip, const float* xc_, const float* yc_,
            const int* voqr_, float* voq_, const float* ac2_, const float* dep2_,
            const float* spcsig_, float* wk_, float* cg_, const float* spcdir_, float* ne_,
            float* ned_, const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_,
            const float* hs_, const int* ionod_);

}  // namespace barracuda::swan
