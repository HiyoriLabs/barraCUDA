#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanConvAccur (SwanConvAccur.ftn90): SwanCompUnstruc's convergence check
// by relative and overall changes (NUMERIC ACCUR, PNUMS(21) = 0), once per
// iteration, over the vertices of an unstructured grid in their order. At
// each active vertex it computes this iteration's significant wave height
// and mean period from AC2 into hscurr and tmcurr, where the last
// iteration's were, with their changes in delhs and deltm, and counts the
// vertex as converged where each change is within PNUMS(1) times the last
// iteration's value or within PNUMS(15) (height) or PNUMS(16) (period)
// times the last iteration's mean over the active vertices. Boundary
// vertices count as any other. Inactive vertices get 1E-20 for both, and
// no change. accur becomes the percentage of active vertices that have
// converged, rounded up to two decimals, and stays as it is when no vertex
// is active. At a test point (XYTST, vertex numbers) the relative changes go
// to PRINT.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanconvaccur(model::Modules& m, fortran::Io& io, float& accur, float* hscurr_, float* tmcurr_,
                   float* delhs_, float* deltm_, const int* xytst_, const float* spcsig_,
                   const float* ac2_);

}  // namespace barracuda::swan
