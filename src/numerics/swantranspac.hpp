#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanTranspAc (SwanTranspAc.ftn90): the propagation terms of the action
// balance equation at vertex vs(1) of an unstructured grid, as the system
// that SOLPRE, SOLMAT, SWSIP and SOLMT1 solve: the right-hand side rhs and
// the matrix amat, whose third index is the main diagonal (1), the lower and
// upper diagonals in frequency (2 and 3) and in direction (4 and 5). It
// clears amat, rhs, leakcf, trac0 and trac1, then adds, for the bins of the
// sweep:
// - the transport in geographic space (SwanTranspX);
// - the correction for the garden-sprinkler effect where WAVAGE is positive
//   (SwanGSECorr);
// - refraction, where IREFR is set (STRSD);
// - the frequency shift, where the depth changes in time (DYNDEP) or there
//   is a current (ICUR) and ITFRE is set: implicitly (STRSSI, PNUMS(8) 1) or
//   explicitly (STRSSB, PNUMS(8) 2), which marks the bins a counter-current
//   blocks in anyblk. Otherwise anyblk keeps what it held.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swantranspac(model::Sweep& m, fortran::Io& io, float* amat_, float* rhs_,
                               float* leakcf_, const float* ac2_, const float* ac1_,
                               const float* cgo_, const float* cax_, const float* cay_,
                               const float* cad_, const float* cas_, const bool* anybin_,
                               const float* rdx_, const float* rdy_, const float* spcsig_,
                               const float* spcdir_, const float* obredf_, const int* idcmin_,
                               const int* idcmax_, const int* iscmin_, const int* iscmax_,
                               int iddlow, int iddtop, int isslow, int isstop, bool* anyblk_,
                               float* trac0_, float* trac1_);
BARRACUDA_SWEEP_HOST(swantranspac)

}  // namespace barracuda::swan
