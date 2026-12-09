#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFTIM (swancom4.f): the triad interactions of the full triad interaction
// model with a parametrized bispectrum (ITRIAD = 2 or 3). The interpolation
// weights qtl1(MSC4D,2) and the coupling coefficients qtl2(MSC4D,4) come from
// FAC3WW. The source term goes into imatra and imatda by the Patankar rule,
// and on the host (model::kRecordAdddis) into redc0 and redc1.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swftim(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
                         float* imatra_, float* imatda_, float* redc0_, float* redc1_, int iddlow,
                         int iddtop, int isstop, const int* idcmin_, const int* idcmax_,
                         float* pltri_, const float* ursell_, const float* biphas_,
                         const float* qtl1_, const float* qtl2_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swftim(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            float* imatra_, float* imatda_, float* redc0_, float* redc1_, int iddlow, int iddtop,
            int isstop, const int* idcmin_, const int* idcmax_, float* pltri_, const float* ursell_,
            const float* biphas_, const float* qtl1_, const float* qtl2_);

}  // namespace barracuda::swan
