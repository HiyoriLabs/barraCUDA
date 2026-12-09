#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND0_NRL (SdsBabanin.f90): the linear wind input of SWIND0 for every
// bin, reduced above 1 Hz and, where its stress would exceed 1% of the stress
// from the friction velocity ufric, scaled down to that 1%. It stores the
// input of the bins above 0.7 fpm (fpm, the Pierson-Moskowitz frequency, is
// set here) into memsina at the current grid point. FILSIN adds it to the
// matrix later.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swind0_nrl(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                             const bool* anywnd_, float ufric, float& fpm, float* memsina_,
                             const float* spcdir_, const float* kwave_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swind0_nrl(model::Modules& m, fortran::Io& io, const float* spcsig_, float thetaw,
                const bool* anywnd_, float ufric, float& fpm, float* memsina_, const float* spcdir_,
                const float* kwave_);

}  // namespace barracuda::swan
