#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSNL8 (swancom4.f): the quadruplet interactions of the discrete
// interaction approximation on the full circle with piecewise-constant
// instead of bilinear interpolation (IQUAD = 8): each interacting wave number
// takes the bin nearest to it, WWINT(21:24) from FAC4WW. Like SWSNL3 it works
// in a folded direction space over ue, sa1, sa2 and sfnl, but it clears none
// of them, and the source term of every bin of the current grid point goes
// into memnl4 for FILNL3.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swsnl8(model::Sweep& m, fortran::Io& io, const int* wwint_, float* ue_,
                         float* sa1_, float* sa2_, const float* spcsig_, float snlc1, float dal1,
                         float dal2, float dal3, float* sfnl_, const float* dep2_,
                         const float* ac2_, float kmespc, float* memnl4_, float fachfr);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swsnl8(model::Modules& m, fortran::Io& io, const int* wwint_, float* ue_, float* sa1_,
            float* sa2_, const float* spcsig_, float snlc1, float dal1, float dal2, float dal3,
            float* sfnl_, const float* dep2_, const float* ac2_, float kmespc, float* memnl4_,
            float fachfr);

}  // namespace barracuda::swan
