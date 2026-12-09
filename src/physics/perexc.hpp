#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PEREXC (swancom4.ftn): dell, the ratio of the distance to the coast,
// estimated from the depth and the bottom slope, to the period of energy
// exchange between the first and second harmonics of the peak frequency
// (Saprykina et al., 2017).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void perexc(model::Sweep& m, fortran::Io& io, float& dell, const float* dep2_,
                         const float* ac2_, const float* spcsig_, const float* rdx_,
                         const float* rdy_, const float* botlv_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void perexc(model::Modules& m, fortran::Io& io, float& dell, const float* dep2_, const float* ac2_,
            const float* spcsig_, const float* rdx_, const float* rdy_, const float* botlv_);

}  // namespace barracuda::swan
