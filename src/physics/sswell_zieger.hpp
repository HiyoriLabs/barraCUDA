#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSWELL_ZIEGER (SdsBabanin.f90): the dissipation of swell by turbulence in
// the water after Zieger et al. (2015), eq. 23, with the coefficient B1Z of
// SWCOMM3. The rate 2/3 B1Z sigma sqrt(Bn) comes from the saturation Bn of
// the spectrum ac2 at the current grid point KCGRD(1), scaled by the
// directional width, and goes into the diagonal imatda and, on the host
// (model::kRecordAdddis), into dissc1(:,:,4) in the directions of the sweep
// at the frequencies up to isstop, and with testfl its negative into plswel
// at test point iptst.

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void sswell_zieger(model::Sweep& m, fortran::ArrayView<const float, 1> spcsig,
                                fortran::ArrayView<const float, 2> kwave,
                                fortran::ArrayView<const float, 3> ac2,
                                fortran::ArrayView<const float, 2> cg, int isstop,
                                fortran::ArrayView<const int, 1> idcmin,
                                fortran::ArrayView<const int, 1> idcmax, int mdc,
                                fortran::ArrayView<float, 3> dissc1,
                                fortran::ArrayView<float, 2> imatda, bool testfl, int iptst,
                                fortran::ArrayView<float, 3> plswel);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void sswell_zieger(model::Modules& m, fortran::ArrayView<const float, 1> spcsig,
                   fortran::ArrayView<const float, 2> kwave, fortran::ArrayView<const float, 3> ac2,
                   fortran::ArrayView<const float, 2> cg, int isstop,
                   fortran::ArrayView<const int, 1> idcmin, fortran::ArrayView<const int, 1> idcmax,
                   int mdc, fortran::ArrayView<float, 3> dissc1,
                   fortran::ArrayView<float, 2> imatda, bool testfl, int iptst,
                   fortran::ArrayView<float, 3> plswel);

}  // namespace barracuda::swan
