#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SMUD (swancom2.f): dissipation by a viscous fluid mud layer after Ng (2000).
// Where kmud(:,1) times the depth at the current point is below 10, the rate 2
// dmw(:,1) cgmud(:,1) goes into the diagonal imatda and, on the host
// (model::kRecordAdddis), into dissc1(:,:,7) in the directions of the sweep at
// the frequencies up to isstop, and with TESTFL its negative into plmud. SOURCE
// passes KWAVE and CGO as kmud and cgmud.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void smud(model::Sweep& m, fortran::Io& io, const float* dep2_, float* imatda_,
                       const float* kmud_, const float* cgmud_, const float* dmw_,
                       const int* idcmin_, const int* idcmax_, int isstop, float* dissc1_,
                       float* plmud_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void smud(model::Modules& m, fortran::Io& io, const float* dep2_, float* imatda_,
          const float* kmud_, const float* cgmud_, const float* dmw_, const int* idcmin_,
          const int* idcmax_, int isstop, float* dissc1_, float* plmud_);

}  // namespace barracuda::swan
