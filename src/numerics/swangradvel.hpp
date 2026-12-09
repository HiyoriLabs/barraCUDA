#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGradVel (SwanGradVel.ftn90): at vertex ivert of an unstructured grid,
// the gradients (duxdx, duxdy, duydx, duydy) of the current (ux2, uy2), for
// the frequency shift and the turning rate (ITFRE or IREFR), from the
// Green-Gauss theorem over the vertex's centroid dual, as SwanGradDepthorK
// takes the depth's. They are zero where neither process is on, with the QC
// model (IQCM), at a boundary vertex, and where a cell of the dual has a
// vertex no deeper than DEPMIN in dep2; a dual of no positive area is an
// error. In spherical coordinates they are per metre.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swangradvel(model::Sweep& m, fortran::Io& io, const float* dep2_,
                              const float* ux2_, const float* uy2_, float& duxdx, float& duxdy,
                              float& duydx, float& duydy, int ivert);
BARRACUDA_SWEEP_HOST(swangradvel)

}  // namespace barracuda::swan
