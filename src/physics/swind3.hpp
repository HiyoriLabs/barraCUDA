#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND3 (swancom3.ftn): the exponential wind input of Snyder et al. (1981)
// as modified by Komen et al. (1984), added to imatra and, on the host
// (model::kRecordAdddis), genc0 for the bins of the current sweep, scaled
// down by the local ice fraction aiceloc.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swind3(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                         const float* kwave_, float* imatra_, float* genc0_, const int* idcmin_,
                         const int* idcmax_, const float* ac2_, float ufric, float fpm,
                         float* plwnds_, int isstop, const float* spcdir_, const bool* anywnd_,
                         float aiceloc);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swind3(model::Modules& m, fortran::Io& io, const float* spcsig_, float thetaw,
            const float* kwave_, float* imatra_, float* genc0_, const int* idcmin_,
            const int* idcmax_, const float* ac2_, float ufric, float fpm, float* plwnds_,
            int isstop, const float* spcdir_, const bool* anywnd_, float aiceloc);

}  // namespace barracuda::swan
