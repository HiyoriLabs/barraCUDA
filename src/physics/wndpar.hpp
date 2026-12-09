#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WNDPAR (swancom3.ftn): the wind input of the first- and second-generation
// models (IGEN 1 and 2) at point KCGRD(1). For each bin of the wind sector
// idwmin..idwmax up to isstop, it sets the action limit alimw of the
// saturated spectrum and whether the bin is growing (groww). Then, over the
// directions idcmin..idcmax of the sweep, it adds the linear and
// exponential growth of the growing bins, and the relaxation of the others
// towards their limit, to imatra, imatda and, on the host
// (model::kRecordAdddis), genc0 and genc1. With IWIND 2,
// etotw is set by WINDP2.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void wndpar(model::Sweep& m, fortran::Io& io, int isstop, int idwmin, int idwmax,
                         const int* idcmin_, const int* idcmax_, const float* dep2_, float wind10,
                         float* genc0_, float* genc1_, float thetaw, const float* ac2_,
                         const float* kwave_, float* imatra_, float* imatda_, const float* spcsig_,
                         const float* cgo_, float* alimw_, bool* groww_, float& etotw,
                         float* plwnds_, float* plwndd_, const float* spcdir_, int iter,
                         float aiceloc);
BARRACUDA_SWEEP_HOST(wndpar)

}  // namespace barracuda::swan
