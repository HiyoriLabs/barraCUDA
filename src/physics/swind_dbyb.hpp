#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND_DBYB (SdsBabanin.f90): the wind input of Donelan, Babanin, Young and
// Banner after Rogers et al. (2012), with a growth rate from the saturation
// spectrum Bn and from (U/c cos - 1)**2 in the directions of anywnd, where U
// is wind10 with TRUE_U10 and WNDSCL ufric otherwise. CALC_LFACTOR reduces it
// at high frequencies by the factor RDFSIN so that the stress of the waves,
// with the stress of the linear input memsina, stays below the stress of
// ufric, and gives the roughness length zelen at the current grid point.
// With ZIEGER, a negative input against the wind, scaled by RDCOEF, is added
// in every direction. The input over sigma goes into memsinb at the current
// grid point; FILSIN adds it to the matrix.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void swind_dbyb(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                             const float* kwave_, const float* memsina_, float* memsinb_,
                             const float* ac2_, float ufric, float wind10, const float* spcdir_,
                             const bool* anywnd_, const float* cg_, float* zelen_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swind_dbyb(model::Modules& m, fortran::Io& io, const float* spcsig_, float thetaw,
                const float* kwave_, const float* memsina_, float* memsinb_, const float* ac2_,
                float ufric, float wind10, const float* spcdir_, const bool* anywnd_,
                const float* cg_, float* zelen_);

}  // namespace barracuda::swan
