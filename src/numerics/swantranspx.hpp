#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanTranspX (SwanTranspX.ftn90): the transport in geographic space at
// vertex vs(1) of an unstructured grid, by the lowest-order upwind scheme
// over the cell whose other vertices, vs(2) and vs(3), are upwave of it. For
// the frequencies isslow to isstop and, for each, the directions idcmin to
// idcmax, the main diagonal amat(:,:,1) gains the outflow, with the velocity
// at the vertex and the contravariant base rdx, rdy, and the right-hand side
// rhs the inflow from the upwave vertices, reduced by the obstacle
// transmission obredf; trac0 and trac1 gain them too. On spherical
// coordinates (KSPHER) the inflow's y-terms are scaled by COSLAT. In a
// nonstationary run (NSTATC 1) the time derivative is added, with the
// previous action density from ac2 if ITERMX is 1 and from ac1 otherwise.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swantranspx(model::Sweep& m, fortran::Io& io, float* amat_, float* rhs_,
                              const float* ac2_, const float* ac1_, const float* cax_,
                              const float* cay_, const float* rdx_, const float* rdy_,
                              const float* obredf_, const int* idcmin_, const int* idcmax_,
                              int isslow, int isstop, float* trac0_, float* trac1_);
BARRACUDA_SWEEP_HOST(swantranspx)

}  // namespace barracuda::swan
