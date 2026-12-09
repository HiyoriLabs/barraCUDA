#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGradDepthorK (SwanGradDepthorK.ftn90): at vertex ivert of an
// unstructured grid, the gradient (dhdx, dhdy) of the depth dep2, or the
// gradients (dkdx, dkdy) of the wave numbers of the MSC relative frequencies
// spcsig, for the turning rate. Each comes from the Green-Gauss theorem over
// the vertex's centroid dual, the polygon through the centroids of the cells
// around it, taking the gradient constant there. The depth gradient serves the
// frequency shift in a current (ITFRE and ICUR) and refraction from the depth
// (IREFR with PNUMS(32) 0); the wave number gradient serves refraction from
// the wave numbers (IREFR with PNUMS(32) 1), over a mud layer of thickness
// mudl2 or PMUD(1) with IMUD 1. Both are zero where neither process needs
// them, at a boundary vertex, and where a cell of the dual has a vertex no
// deeper than DEPMIN; a dual of no positive area is an error. In spherical
// coordinates they are per metre.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swangraddepthork(model::Sweep& m, fortran::Io& io, const float* dep2_,
                                   const float* mudl2_, const float* spcsig_, float& dhdx,
                                   float& dhdy, float* dkdx_, float* dkdy_, int ivert);
BARRACUDA_SWEEP_HOST(swangraddepthork)

}  // namespace barracuda::swan
