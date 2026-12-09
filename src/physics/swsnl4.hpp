#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSNL4 (swancom4.f): the quadruplet interactions of the multiple discrete
// interaction approximation (IQUAD = 4) on the full circle, for the
// configuration idia, whose lambda FAC4WW has just set up. The coefficients
// are CNL4_1(idia) and CNL4_2(idia). The source term of every bin of the
// current grid point goes into memnl4 for FILNL3: the first configuration
// stores it, the others add to it.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swsnl4(model::Sweep& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
                         const float* spcsig_, float snlc1, float dal1, float dal2, float dal3,
                         const float* dep2_, const float* ac2_, float kmespc, float* memnl4_,
                         float fachfr, int idia, int iter);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swsnl4(model::Modules& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
            const float* spcsig_, float snlc1, float dal1, float dal2, float dal3,
            const float* dep2_, const float* ac2_, float kmespc, float* memnl4_, float fachfr,
            int idia, int iter);

}  // namespace barracuda::swan
