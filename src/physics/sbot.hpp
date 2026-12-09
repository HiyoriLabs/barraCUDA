#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SBOT (swancom2.ftn): bottom friction at point KCGRD(1), when IBOT is at
// least 1 and the depth there is positive. The coefficient per frequency is
// JONSWAP's (IBOT 1), Collins' (2), Madsen et al.'s (3), JONSWAP's varying
// with the directional spreading (4), or Smith et al.'s with ripples (5),
// whose friction factor SBOT stores in frcoef at the first point of a sweep.
// varfr takes Collins' and Madsen's coefficients from frcoef instead of
// PBOT. For each frequency up to isstop whose kd is below 10 it adds the
// rate, plus Collins' current term, to imatda and, on the host
// (model::kRecordAdddis), dissc1(:,:,3) over the
// directions idcmin..idcmax, and when TESTFL is set records minus it in
// plbtfr(:,:,IPTST).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sbot(model::Sweep& m, fortran::Io& io, float abrbot, const float* dep2_,
                       const float* ecos_, const float* esin_, const float* ac2_, float* imatda_,
                       const float* kwave_, const float* spcsig_, const float* ubot_,
                       const float* ux2_, const float* uy2_, const int* idcmin_, const int* idcmax_,
                       int it, int iter, int swpdir, float* plbtfr_, int isstop, float* dissc1_,
                       bool varfr, float* frcoef_);
BARRACUDA_SWEEP_HOST(sbot)

}  // namespace barracuda::swan
