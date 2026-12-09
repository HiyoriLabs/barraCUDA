#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDNCTA (swancom4.f): the triad interactions of the distributed
// noncollinear triad approximation (ITRIAD = 5 without TCOLL): the
// distributed collinear approximation of Booij et al. (2009), with the
// coupling corrected for noncollinear pairs. The interpolation weights and
// coupling coefficients qtl1 and qtl2 (MSC4D,2) come from FAC3WW. The source
// term goes into imatra and imatda, and on the host (model::kRecordAdddis)
// into redc0 and redc1.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swdncta(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                          const float* cgo_, const float* spcsig_, const float* spcdir_,
                          const float* kwave_, float* imatra_, float* imatda_, float* redc0_,
                          float* redc1_, int iddlow, int iddtop, int isstop, const int* idcmin_,
                          const int* idcmax_, float etot, float sigm, float* pltri_,
                          const float* ursell_, const float* biphas_, const float* qtl1_,
                          const float* qtl2_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swdncta(model::Modules& m, fortran::Io& io, const float* ac2_, const float* dep2_,
             const float* cgo_, const float* spcsig_, const float* spcdir_, const float* kwave_,
             float* imatra_, float* imatda_, float* redc0_, float* redc1_, int iddlow, int iddtop,
             int isstop, const int* idcmin_, const int* idcmax_, float etot, float sigm,
             float* pltri_, const float* ursell_, const float* biphas_, const float* qtl1_,
             const float* qtl2_);

}  // namespace barracuda::swan
