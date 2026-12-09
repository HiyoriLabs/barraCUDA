#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ACTION (swancom1.ftn): the propagation terms of the action balance
// equation at one grid point, for the frequencies 1 to isstop and, for
// each, the directions idcmin to idcmax of the sweep. It clears imatla,
// imatua, imat5l, imat6u and, on the host (model::kRecordAdddis), leakc1,
// trac0 and trac1, then adds the terms to the matrix:
// - in geographical space, with the S&L scheme (SANDL, PROPSL 3), SORDUP
//   (PROPSL 2) or BSBT (STRSXY, otherwise);
// - in frequency space, where the depth changes in time (dyndep) or there
//   is a current, and frequency shifting is on (ITFRE), implicitly
//   (STRSSI, PNUMS(8) 1) or explicitly (STRSSB, PNUMS(8) 2);
// - in direction space, with refraction (IREFR), by the upwind-central
//   scheme (STRSD, PROPFL 0) or the flux limiter (SWFLXD, PROPFL 1).
// imatda and imatra gain the terms, and STRSSB sets anyblk. swpdir, ix,
// iy, ksx, ksy, xcgrid, ycgrid, iter and kgrpnt are not used. On a device,
// cax_at and cay_at give the velocities at the stencil's points other than
// the centre, and cgo1, ux1 and uy1 the old time level's that S&L reads
// (sandl.hpp).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "numerics/sproxy.hpp"

namespace barracuda::swan {

BARRACUDA_HD void action(
    model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_, const float* spcsig_,
    const float* ac2_, const float* cax_, const float* cay_, const float* cas_, const float* cad_,
    float* imatla_, float* imatda_, float* imatua_, float* imatra_, float* imat5l_, float* imat6u_,
    const int* iscmin_, const int* iscmax_, int iddlow, int iddtop, int isstop, bool* anyblk_,
    const bool* anybin_, float* leakc1_, const float* ac1_, bool dyndep, const float* rdx_,
    const float* rdy_, int swpdir, int ix, int iy, int ksx, int ksy, const float* xcgrid_,
    const float* ycgrid_, int iter, const int* kgrpnt_, const float* obredf_, const float* cax1_,
    const float* cay1_, const float* spcdir_, const float* cgo_, float* trac0_,
    float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax_at,
                                      const StencilVelocities& cay_at, const float* cgo1,
                                      const float* ux1, const float* uy1));
BARRACUDA_SWEEP_HOST(action)

}  // namespace barracuda::swan
