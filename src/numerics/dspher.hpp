#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DSPHER (swancom5.ftn): adds to the directional propagation velocity cad
// of the stencil's central point the turning of wave rays on a sphere,
// from the latitude of that point.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void dspher(model::Sweep& m, fortran::Io& io, float* cad_, const float* cax_,
                         const float* cay_, const bool* anybin_, const float* ycgrid_,
                         const float* ecos_, const float* esin_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were.
void dspher(model::Modules& m, fortran::Io& io, float* cad_, const float* cax_, const float* cay_,
            const bool* anybin_, const float* ycgrid_, const float* ecos_, const float* esin_);

}  // namespace barracuda::swan
