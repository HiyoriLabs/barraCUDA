#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanPropvelX (SwanPropvelX.ftn90): at the ICMAX vertices vs of the
// computational stencil of an unstructured grid, the propagation velocities
// cax and cay in geographic space of every spectral bin: the group velocities
// cgo along the spectral directions, whose cosines and sines are ecos and
// esin, times the diffraction parameter DIFPARAM with diffraction (IDIFFR and
// PDIFFR(3) not 0), plus the current (ux2, uy2) with ICUR.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swanpropvelx(model::Sweep& m, fortran::Io& io, float* cax_, float* cay_,
                               const float* ux2_, const float* uy2_, const float* cgo_,
                               const float* ecos_, const float* esin_);
BARRACUDA_SWEEP_HOST(swanpropvelx)

}  // namespace barracuda::swan
