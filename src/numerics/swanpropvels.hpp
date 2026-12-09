#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanPropvelS (SwanPropvelS.ftn90): at vertex vs(1) of an unstructured grid,
// the centre of the computational stencil, the propagation velocities in
// direction, cad (the turning rate), and in frequency, cas (the frequency
// shift), of the spectral bins of the directions iddlow-1 to iddtop+1 of a
// sweep, taken round the circle. cas (ITFRE) comes from the depth's change in
// time (DYNDEP) and the current over the depth's and the current's gradients
// (ICUR). cad (IREFR) comes from the depth's gradient (PNUMS(32) 0) or the
// wave numbers' (1), with diffraction (IDIFFR), the current's shear (ICUR)
// and the earth's curvature (KSPHER), and is limited at low frequencies
// (PNUMS(29)). Courant numbers limit either (PNUMS(33) and PNUMS(35)). Both
// are zero where neither process is on, and where a vertex of the stencil is
// no deeper than DEPMIN.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swanpropvels(model::Sweep& m, fortran::Io& io, float* cad_, float* cas_,
                               const float* ux2_, const float* uy2_, const float* dep1_,
                               const float* dep2_, const float* cax_, const float* cay_,
                               const float* kwave_, const float* cgo_, const float* spcsig_,
                               int iddlow, int iddtop, const float* ecos_, const float* esin_,
                               const float* coscos_, const float* sincos_, const float* sinsin_,
                               const float* rdx_, const float* rdy_, float dhdx, float dhdy,
                               const float* dkdx_, const float* dkdy_, float duxdx, float duxdy,
                               float duydx, float duydy);
BARRACUDA_SWEEP_HOST(swanpropvels)

}  // namespace barracuda::swan
