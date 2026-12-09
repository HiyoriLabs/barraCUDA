#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND5 (swancom3.ftn): the exponential wind input of Snyder et al. as
// modified by Komen et al., for the third-generation model (IWIND 5), at
// point KCGRD(1). For each bin of the sweep idcmin..idcmax up to isstop
// whose direction has wind (anywnd), it adds the growth rate times the
// action to imatra and, on the host (model::kRecordAdddis), genc0 (and plwnds
// when TESTFL). IWCAP 7 selects the
// coefficients of Alves and Banner.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swind5(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                         int isstop, float ufric, const float* kwave_, float* imatra_,
                         const int* idcmin_, const int* idcmax_, const float* ac2_,
                         const bool* anywnd_, float* plwnds_, const float* spcdir_, float* genc0_,
                         float aiceloc);
BARRACUDA_SWEEP_HOST(swind5)

}  // namespace barracuda::swan
