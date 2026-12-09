#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGSECorr (SwanGSECorr.ftn90): the correction for the garden-sprinkler
// effect at vertex vs(1) of an unstructured grid: a diffusion in geographic
// space whose coefficients along and across the direction of propagation
// grow with the wave age WAVAGE, the first with the spread of the group
// velocity cgo over the frequency bin, the second with the directional
// resolution DDIR. For the frequencies isslow to isstop and, for each, the
// directions idcmin to idcmax, the divergence of the diffusive flux of the
// action density ac2 over the dual cell made by the centroids of the cells
// around the vertex is added to rhs and taken from trac0. Nothing is added
// at a boundary vertex, nor where the dual cell's area is not positive, as
// on a grid whose cells run clockwise. On spherical coordinates (KSPHER) the
// derivatives are scaled to metres.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swangsecorr(model::Sweep& m, fortran::Io& io, float* rhs_, const float* ac2_,
                              const float* cgo_, const float* spcdir_, const int* idcmin_,
                              const int* idcmax_, int isslow, int isstop, float* trac0_);
BARRACUDA_SWEEP_HOST(swangsecorr)

}  // namespace barracuda::swan
