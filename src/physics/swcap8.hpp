#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCAP8 (swancom2.f): the whitecapping of Babanin et al. after Rogers et al.
// (2012), IWCAP 8. CALC_SDS gives the rate Sds/E for the spectrum E(f) at
// the current grid point; it goes into the diagonal imatda and, on the host
// (model::kRecordAdddis), into dissc1 in the directions of the sweep at the
// frequencies up to isstop, and with TESTFL its negative into plwcap.
// Nothing happens unless etot and ETOT2, ETOT4, ACTOT and EDRKTOT of M_WCAP
// are positive.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swcap8(model::Sweep& m, fortran::Io& io, const float* spcdir_,
                         const float* spcsig_, const float* kwave_, const float* ac2_,
                         const int* idcmin_, const int* idcmax_, int isstop, float etot,
                         float* imatda_, float* imatra_, float* plwcap_, const float* cgo_,
                         float ufric, const float* dep2_, float* dissc1_, float* dissc0_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swcap8(model::Modules& m, fortran::Io& io, const float* spcdir_, const float* spcsig_,
            const float* kwave_, const float* ac2_, const int* idcmin_, const int* idcmax_,
            int isstop, float etot, float* imatda_, float* imatra_, float* plwcap_,
            const float* cgo_, float ufric, const float* dep2_, float* dissc1_, float* dissc0_);

}  // namespace barracuda::swan
