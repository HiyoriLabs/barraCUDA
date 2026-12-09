#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSNL1 (swancom4.f): the quadruplet interactions of the discrete
// interaction approximation (IQUAD = 1) for the bins of the current sweep at
// the current grid point, with their diagonal term for the implicit scheme.
// It fills the work arrays ue, sa1, sa2, da1c to da2m, sfnl and dsnl over
// MSC4MI:MSC4MA x MDC4MI:MDC4MA, the extended spectrum that FAC4WW set up,
// and adds the source term to imatra and the diagonal term to imatda, and on
// the host (model::kRecordAdddis) to redc0 and redc1 (subtracted), for the
// directions idcmin to idcmax of each frequency up to isstop. iddlow and
// iddtop are the sweep's direction range; 1 and MDC mean the full circle.
// With TESTFL it also fills plnl4s and plnl4d at the test point.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swsnl1(model::Sweep& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
                         const float* wwswg_, const int* idcmin_, const int* idcmax_, float* ue_,
                         float* sa1_, float* sa2_, float* da1c_, float* da1p_, float* da1m_,
                         float* da2c_, float* da2p_, float* da2m_, const float* spcsig_,
                         float snlc1, float kmespc, float fachfr, int isstop, float dal1,
                         float dal2, float dal3, float* sfnl_, float* dsnl_, const float* dep2_,
                         const float* ac2_, float* imatda_, float* imatra_, float* plnl4s_,
                         float* plnl4d_, int iddlow, int iddtop, float* redc0_, float* redc1_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swsnl1(model::Modules& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
            const float* wwswg_, const int* idcmin_, const int* idcmax_, float* ue_, float* sa1_,
            float* sa2_, float* da1c_, float* da1p_, float* da1m_, float* da2c_, float* da2p_,
            float* da2m_, const float* spcsig_, float snlc1, float kmespc, float fachfr, int isstop,
            float dal1, float dal2, float dal3, float* sfnl_, float* dsnl_, const float* dep2_,
            const float* ac2_, float* imatda_, float* imatra_, float* plnl4s_, float* plnl4d_,
            int iddlow, int iddtop, float* redc0_, float* redc1_);

}  // namespace barracuda::swan
