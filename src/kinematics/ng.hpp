#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NG (swanser.ftn): the wave number wkdr and dissipation rate diss over a
// viscous mud layer (Ng 2000), from the mud-free wave number wk at water
// depth h_wdepth. dtilde is the mud depth over the mud Stokes boundary layer
// thickness sbltm, zeta the ratio of mud to water boundary layer thickness
// and gamma the ratio of water to mud density. sigma is unused.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void ng(model::Sweep& m, fortran::Io& io, float sigma, float h_wdepth, float dtilde,
                     float zeta, float sbltm, float gamma, float wk, float& wkdr, float& diss);
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void ng(model::Modules& m, fortran::Io& io, float sigma, float h_wdepth, float dtilde, float zeta,
        float sbltm, float gamma, float wk, float& wkdr, float& diss);

}  // namespace barracuda::swan
