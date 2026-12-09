#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSWELL_ARDHUIN (SdsBabanin.f90): the dissipation of swell by the air above
// it after Ardhuin et al. (2010), as SSWELL_ROGERS but with the turbulent
// rate fe depending on the angle between each direction and the wind
// direction thetaw, on the friction velocity ufric and on the orbital
// velocity. The rate goes into the diagonal imatda and, on the host
// (model::kRecordAdddis), into dissc1(:,:,4) in the directions of the sweep
// at the frequencies up to isstop, and with testfl its negative into plswel
// at test point iptst. cgo is not used.

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void sswell_ardhuin(model::Sweep& m, fortran::ArrayView<const float, 1> spcsig,
                                 float thetaw, fortran::ArrayView<const float, 2> kwave,
                                 fortran::ArrayView<const int, 1> idcmin,
                                 fortran::ArrayView<const int, 1> idcmax, int isstop,
                                 fortran::ArrayView<float, 3> dissc1, float etot,
                                 fortran::ArrayView<float, 2> imatda,
                                 fortran::ArrayView<const float, 2> spcdir, float ufric,
                                 float urmstop, float grav, float rhoaw, bool testfl, int iptst,
                                 fortran::ArrayView<float, 3> plswel, int mdc,
                                 fortran::ArrayView<const float, 2> cgo, float cdsv);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void sswell_ardhuin(model::Modules& m, fortran::ArrayView<const float, 1> spcsig, float thetaw,
                    fortran::ArrayView<const float, 2> kwave,
                    fortran::ArrayView<const int, 1> idcmin,
                    fortran::ArrayView<const int, 1> idcmax, int isstop,
                    fortran::ArrayView<float, 3> dissc1, float etot,
                    fortran::ArrayView<float, 2> imatda, fortran::ArrayView<const float, 2> spcdir,
                    float ufric, float urmstop, float grav, float rhoaw, bool testfl, int iptst,
                    fortran::ArrayView<float, 3> plswel, int mdc,
                    fortran::ArrayView<const float, 2> cgo, float cdsv);

}  // namespace barracuda::swan
