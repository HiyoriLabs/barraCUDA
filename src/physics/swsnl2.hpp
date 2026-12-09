#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSNL2 (swancom4.ftn): the quadruplet interactions by the Discrete
// Interaction Approximation, computed explicitly (IQUAD 2) for the bins of
// one sweep. From the action densities at KCGRD(1), extended beyond the
// highest frequency with the tail factor fachfr, it fills the work arrays
// ue, sa1 and sa2 over the frequencies and directions RANGE4 set in wwint,
// then adds each bin's sfnl/sigma between idcmin and idcmax, up to isstop, to
// imatra and, on the host (model::kRecordAdddis), redc0(:,:,1) where
// positive, and otherwise divided by the action density to imatda
// (subtracted) and, on the host, redc1(:,:,1). With TESTFL it also
// stores sfnl/sigma in plnl4s(:,:,IPTST). The work arrays and sfnl are
// dimensioned (MSC4MI:MSC4MA, MDC4MI:MDC4MA), as FAC4WW set the bounds; AF11
// is FAC4WW's too.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swsnl2(model::Sweep& m, fortran::Io& io, int iddlow, int iddtop,
                         const int* wwint_, const float* wwawg_, float* ue_, float* sa1_,
                         int isstop, float* sa2_, const float* spcsig_, float snlc1, float dal1,
                         float dal2, float dal3, float* sfnl_, const float* dep2_,
                         const float* ac2_, float kmespc, float* redc0_, float* redc1_,
                         float* imatda_, float* imatra_, float fachfr, float* plnl4s_,
                         const int* idcmin_, const int* idcmax_);
BARRACUDA_SWEEP_HOST(swsnl2)

}  // namespace barracuda::swan
