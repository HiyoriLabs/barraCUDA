#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPSEL (swancom5.ftn): selects the spectral bins that propagate into the
// current sweep, anybin, and their limits: the direction sectors idcmin and
// idcmax per frequency, the frequency range iscmin and iscmax per direction,
// and the overall ranges iddlow to iddtop (idtot bins) and 1 to isstop
// (istot bins).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swpsel(model::Sweep& m, fortran::Io& io, int swpdir, int* idcmin_, int* idcmax_,
                         const float* cax_, const float* cay_, bool* anybin_, int* iscmin_,
                         int* iscmax_, int& idtot, int& istot, int& iddlow, int& iddtop,
                         int& isstop, const float* dep2_, const float* ux2_, const float* uy2_,
                         const float* spcdir_, const float* rdx_, const float* rdy_,
                         const int* kgrpnt_);
BARRACUDA_SWEEP_HOST(swpsel)

}  // namespace barracuda::swan
