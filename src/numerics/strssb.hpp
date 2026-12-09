#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSSB (swancom5.ftn): propagation in frequency space, explicit, as terms
// of the right-hand side, where blocking can occur. For the frequencies 1 to
// isstop and, for each, the directions idcmin to idcmax, a bin whose CFL
// number, the velocity cas over the frequency step against the spatial
// velocities cax and cay with the coefficients rdx and rdy, exceeds CFLMAX
// (PNUMS(19)) is marked in anyblk and gets no term. The others lose the
// divergence of the flux cas*ac2 from imatra, with the scheme blending
// central (CSS, PNUMS(7), 0) and upwind (1) differences; nothing enters
// through the lowest frequency, and waves leave through the highest. On the
// host (model::kRecordAdddis) trac0 gains the terms too. anyblk is cleared
// first; iddlow and iddtop, the directions of the sweep, are only printed.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void strssb(model::Sweep& m, fortran::Io& io, int iddlow, int iddtop,
                         const int* idcmin_, const int* idcmax_, int isstop, const float* cax_,
                         const float* cay_, const float* cas_, const float* ac2_,
                         const float* spcsig_, float* imatra_, bool* anyblk_, const float* rdx_,
                         const float* rdy_, float* trac0_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void strssb(model::Modules& m, fortran::Io& io, int iddlow, int iddtop, const int* idcmin_,
            const int* idcmax_, int isstop, const float* cax_, const float* cay_, const float* cas_,
            const float* ac2_, const float* spcsig_, float* imatra_, bool* anyblk_,
            const float* rdx_, const float* rdy_, float* trac0_);

}  // namespace barracuda::swan
