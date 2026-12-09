#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanConvStopc (SwanConvStopc.ftn90): SwanCompUnstruc's curvature-based
// convergence check (NUMERIC STOPC, PNUMS(21) = 1), once per iteration,
// over the vertices of an unstructured grid in their order. At each active
// vertex it moves the significant wave height and mean period of the last
// iterations back (hscurr to hsprev, tmcurr to tmprev), computes this
// iteration's from AC2 into hscurr and tmcurr, with their changes in delhs
// and deltm, and from hsdifc and tmdifc the curvatures of their iteration
// curves. It counts the vertex as converged where the wave height's change
// is within PNUMS(2), or within PNUMS(1) times the wave height with a
// curvature within PNUMS(15) times it, and the mean period's curvature is
// within PNUMS(16) times the period and its change within the larger of
// PNUMS(1) times the period and PNUMS(3). With the quasi-coherent model
// (IQCM) only the wave height's change counts, within the larger of PNUMS(1)
// times it and PNUMS(2), and a vertex of negative variance gets a wave height
// of -1 and leaves the active vertices. Boundary vertices count as any
// other. Inactive vertices get 1E-20 for both, and no change. accur becomes
// the percentage of active vertices that have converged, rounded up to two
// decimals, and stays as it is when no vertex is active. At a test point
// (XYTST, vertex numbers) the changes and curvatures go to PRINT, but not
// with IQCM.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanconvstopc(model::Modules& m, fortran::Io& io, float& accur, float* hscurr_, float* hsprev_,
                   float* hsdifc_, float* tmcurr_, float* tmprev_, float* tmdifc_, float* delhs_,
                   float* deltm_, const int* xytst_, const float* spcsig_, const float* ac2_);

}  // namespace barracuda::swan
