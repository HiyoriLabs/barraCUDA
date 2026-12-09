#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND0 (swancom3.ftn): the linear wind input of Cavaleri and
// Malanotte-Rizzoli (1981), filtered below the Pierson-Moskowitz frequency
// fpm (set here from the friction velocity), added to imatra and, on the
// host (model::kRecordAdddis), genc0 for the bins of the current sweep,
// scaled down by the local ice fraction aiceloc.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swind0(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         int isstop, const float* spcsig_, float thetaw, const bool* anywnd_,
                         float ufric, float& fpm, float* plwnds_, float* imatra_,
                         const float* spcdir_, float* genc0_, const float* kwave_, float aiceloc);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swind0(model::Modules& m, fortran::Io& io, const int* idcmin_, const int* idcmax_, int isstop,
            const float* spcsig_, float thetaw, const bool* anywnd_, float ufric, float& fpm,
            float* plwnds_, float* imatra_, const float* spcdir_, float* genc0_,
            const float* kwave_, float aiceloc);

}  // namespace barracuda::swan
