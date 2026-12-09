#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSWELL_ROGERS (SdsBabanin.f90): the dissipation of swell by the air above
// it after Rogers et al. (2012), as a rate added to the diagonal imatda and,
// on the host (model::kRecordAdddis), to dissc1(:,:,4) in the directions of
// the sweep at the frequencies up to isstop, and with testfl its negative to
// plswel at test point iptst. The boundary layer is turbulent when the Reynolds number of the orbital
// velocity urmstop and the amplitude of etot exceeds 2E5, with a rate of
// feswell, and laminar otherwise, with a rate of cdsv and kwave. rhoaw is the
// ratio of the densities of air and water. cgo is not used.

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void sswell_rogers(model::Sweep& m, fortran::ArrayView<const float, 1> spcsig,
                                fortran::ArrayView<const float, 2> kwave,
                                fortran::ArrayView<const int, 1> idcmin,
                                fortran::ArrayView<const int, 1> idcmax, int isstop,
                                fortran::ArrayView<float, 3> dissc1, float etot,
                                fortran::ArrayView<float, 2> imatda, float urmstop, float grav,
                                float rhoaw, int mdc, bool testfl, int iptst,
                                fortran::ArrayView<float, 3> plswel,
                                fortran::ArrayView<const float, 2> cgo, float cdsv, float feswell);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void sswell_rogers(model::Modules& m, fortran::ArrayView<const float, 1> spcsig,
                   fortran::ArrayView<const float, 2> kwave,
                   fortran::ArrayView<const int, 1> idcmin, fortran::ArrayView<const int, 1> idcmax,
                   int isstop, fortran::ArrayView<float, 3> dissc1, float etot,
                   fortran::ArrayView<float, 2> imatda, float urmstop, float grav, float rhoaw,
                   int mdc, bool testfl, int iptst, fortran::ArrayView<float, 3> plswel,
                   fortran::ArrayView<const float, 2> cgo, float cdsv, float feswell);

}  // namespace barracuda::swan
