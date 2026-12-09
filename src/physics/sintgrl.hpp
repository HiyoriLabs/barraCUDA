#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINTGRL (swancom1.ftn): the integral parameters of the spectrum at grid
// point KCGRD(1). The total energy etot, first capped, by scaling AC2 down,
// at the energy of the highest wave PSURF(2) times the depth allows; the
// moments of M_WCAP; hs; the near-bottom orbital velocity UBOT, excursion
// abrbot and period TMBOT, and urmstop; on the point's first encounter in a
// sweep, the Ursell number and the biphase of IBIPH; the maximum wave height
// hm of the breaker formulation ISURF, through BRKPAR; and the fraction of
// breakers QB, through FRABRE or, for ISURF 4, Thornton and Guza's formula.
// SWAN leaves the breaker parameter undefined for ISURF 5 and above 7.
//
// SWAN's URMSTOP is an array over the grid points, but SINTGRL sets only the
// element at KCGRD(1), and only SOURCE reads it, at the same point, so the
// port passes that one value.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sintgrl(model::Sweep& m, fortran::Io& io, const float* spcdir_,
                          const float* kwave_, float* ac2_, const float* dep2_, float& qb_loc,
                          float* ursell_, float* biphas_, const float* rdx_, const float* rdy_,
                          float& ac2tot, float& etot, float& abrbot, float* ubot_, float& hs,
                          float* qb_, float& hm, float& kmespc, float& smebrk, float& kteta,
                          float* tmbot_, const float* botlv_, float* gambr_, int swpdir,
                          float& urmstop, int iddlow, int iddtop);
BARRACUDA_SWEEP_HOST(sintgrl)

}  // namespace barracuda::swan
