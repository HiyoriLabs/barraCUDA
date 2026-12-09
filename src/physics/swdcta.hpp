#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDCTA (swancom4.ftn): the triad interactions by the collinear Distributed
// Collinear Triad Approximation (ITRIAD 5 with TCOLL) for the bins of one
// sweep. Where the Ursell number at KCGRD(1) is at least PTRIAD(5), it sums
// the interactions of every pair of frequencies over the directions from
// iddlow to iddtop, using the weights and coupling coefficients FAC3WW stored
// in qtl1 and qtl2, and adds them between idcmin and idcmax, up to isstop:
// the gains to imatra and, on the host (model::kRecordAdddis), redc0(:,:,2),
// and the losses, divided by the action density, to imatda (added) and, on
// the host, redc1(:,:,2) (subtracted). With TESTFL it
// also stores the net interaction in pltri(:,:,IPTST).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swdcta(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                         const float* cgo_, const float* spcsig_, float* imatra_, float* imatda_,
                         float* redc0_, float* redc1_, int iddlow, int iddtop, int isstop,
                         const int* idcmin_, const int* idcmax_, float sigm, float* pltri_,
                         const float* ursell_, const float* biphas_, const float* qtl1_,
                         const float* qtl2_);
BARRACUDA_SWEEP_HOST(swdcta)

}  // namespace barracuda::swan
