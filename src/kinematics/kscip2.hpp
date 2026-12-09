#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// KSCIP2 (swanser.ftn): the dispersion relation over a viscous mud layer of
// thickness dm. Updates the mud-free wave numbers k for mmt relative
// frequencies sig at depth d (from KSCIP1) and recomputes cg, n and nd from
// them, with the mud dissipation rate in dmw.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void kscip2(model::Sweep& m, fortran::Io& io, int mmt, const float* sig_, float d,
                         float* k_, float* cg_, float* n_, float* nd_, float* dmw_, float dm);
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void kscip2(model::Modules& m, fortran::Io& io, int mmt, const float* sig_, float d, float* k_,
            float* cg_, float* n_, float* nd_, float* dmw_, float dm);

}  // namespace barracuda::swan
