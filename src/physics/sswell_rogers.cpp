// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/sswell_rogers.hpp"

#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SSWELL_ROGERS for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void sswell_rogers_body(
    M& /*m*/, fortran::ArrayView<const float, 1> spcsig, fortran::ArrayView<const float, 2> kwave,
    fortran::ArrayView<const int, 1> idcmin, fortran::ArrayView<const int, 1> idcmax, int isstop,
    fortran::ArrayView<float, 3> dissc1, float etot, fortran::ArrayView<float, 2> imatda,
    float urmstop, float grav, float rhoaw, int mdc, bool testfl, int iptst,
    fortran::ArrayView<float, 3> plswel, fortran::ArrayView<const float, 2> /*cgo*/, float cdsv,
    float feswell) {
    // The critical Reynolds number and the kinematic viscosity of air at 20 C.
    constexpr float re_crit = 2.0E+5F;
    constexpr float nu_air = 1.51E-5F;

    // S_swell / E(f,theta).
    fortran::Automatic<float, 1> swdis({isstop});

    const float aorb = 2.0F * math::sqrt(etot);
    const float usigtop = urmstop * math::sqrt(2.0F);
    const float re = 4.0F * usigtop * aorb / nu_air;
    if (re > re_crit) {
        fortran::do_concurrent(1, isstop, [&](int is) {
            swdis(is) = rhoaw * 16.0F * feswell * (spcsig(is) * spcsig(is)) * usigtop / grav;
        });
    } else {
        fortran::do_concurrent(1, isstop, [&](int is) {
            swdis(is) = rhoaw * cdsv * 2.0F * kwave(is, 1) * math::sqrt(2.0F * nu_air * spcsig(is));
        });
    }

    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            imatda(id, is) = imatda(id, is) + swdis(is);
            if constexpr (model::kRecordAdddis) {
                dissc1(id, is, 4) = dissc1(id, is, 4) + swdis(is);
            }
            if (testfl) {
                plswel(id, is, iptst) = -1.F * swdis(is);
            }
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void sswell_rogers(model::Sweep& m, fortran::ArrayView<const float, 1> spcsig,
                                fortran::ArrayView<const float, 2> kwave,
                                fortran::ArrayView<const int, 1> idcmin,
                                fortran::ArrayView<const int, 1> idcmax, int isstop,
                                fortran::ArrayView<float, 3> dissc1, float etot,
                                fortran::ArrayView<float, 2> imatda, float urmstop, float grav,
                                float rhoaw, int mdc, bool testfl, int iptst,
                                fortran::ArrayView<float, 3> plswel,
                                fortran::ArrayView<const float, 2> cgo, float cdsv, float feswell) {
    sswell_rogers_body(m, spcsig, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda, urmstop,
                       grav, rhoaw, mdc, testfl, iptst, plswel, cgo, cdsv, feswell);
}
#endif

void sswell_rogers(model::Modules& m, fortran::ArrayView<const float, 1> spcsig,
                   fortran::ArrayView<const float, 2> kwave,
                   fortran::ArrayView<const int, 1> idcmin, fortran::ArrayView<const int, 1> idcmax,
                   int isstop, fortran::ArrayView<float, 3> dissc1, float etot,
                   fortran::ArrayView<float, 2> imatda, float urmstop, float grav, float rhoaw,
                   int mdc, bool testfl, int iptst, fortran::ArrayView<float, 3> plswel,
                   fortran::ArrayView<const float, 2> cgo, float cdsv, float feswell) {
    sswell_rogers_body(m, spcsig, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda, urmstop,
                       grav, rhoaw, mdc, testfl, iptst, plswel, cgo, cdsv, feswell);
}

}  // namespace barracuda::swan
