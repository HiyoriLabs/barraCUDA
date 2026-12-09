#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPROSD (swancom5.ftn): the propagation velocities cas and cad in frequency
// and direction space at the centre of the stencil, for the directions
// iddlow-1 to iddtop+1 of a sweep. They come from centred differences of the
// depth, phase velocity and current over the stencil, adapted for
// diffraction, and are zero next to dry or dummy points. PNUMS(29), (33) and
// (35) limit them.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sprosd(model::Sweep& m, fortran::Io& io, const float* spcsig_,
                         const float* kwave_, float* cas_, float* cad_, const float* cgo_,
                         const float* dep2_, const float* dep1_, const float* ecos_,
                         const float* esin_, const float* ux2_, const float* uy2_,
                         const float* coscos_, const float* sinsin_, const float* sincos_,
                         const float* rdx_, const float* rdy_, const float* cax_, const float* cay_,
                         const float* xcgrid_, const float* ycgrid_, int iddlow, int iddtop);
BARRACUDA_SWEEP_HOST(sprosd)

}  // namespace barracuda::swan
