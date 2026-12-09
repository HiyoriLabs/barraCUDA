// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/sswell_ardhuin.hpp"

#include <cmath>

#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SSWELL_ARDHUIN for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void sswell_ardhuin_body(M& /*m*/, fortran::ArrayView<const float, 1> spcsig,
                                      float thetaw, fortran::ArrayView<const float, 2> kwave,
                                      fortran::ArrayView<const int, 1> idcmin,
                                      fortran::ArrayView<const int, 1> idcmax, int isstop,
                                      fortran::ArrayView<float, 3> dissc1, float etot,
                                      fortran::ArrayView<float, 2> imatda,
                                      fortran::ArrayView<const float, 2> spcdir, float ufric,
                                      float urmstop, float grav, float rhoaw, bool testfl,
                                      int iptst, fortran::ArrayView<float, 3> plswel, int mdc,
                                      fortran::ArrayView<const float, 2> /*cgo*/, float cdsv) {
    // The critical Reynolds number and the kinematic viscosity of air at 20 C.
    constexpr float re_crit = 2.0E+5F;
    constexpr float nu_air = 1.51E-5F;
    // Ardhuin et al. (2010): s1 from table A1, s2 and s3 from page 1921, and
    // fe of Grant and Madsen of the order of 0.003.
    constexpr float s1 = 0.8F;
    constexpr float s2 = -0.018F;
    constexpr float s3 = 0.015F;
    constexpr float fe_gm = 0.003F;

    // S_swell / E(f,theta), set only in the directions of the sweep.
    fortran::Automatic<float, 2> swdis({mdc, isstop});

    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);

    const float aorb = 2.0F * math::sqrt(etot);
    const float usigtop = urmstop * math::sqrt(2.0F);
    const float re = 4.0F * usigtop * aorb / nu_air;

    // Here and below each frequency is one iteration of a DO CONCURRENT,
    // which runs over the directions of the sweep in SWAN's order.
    if (re > re_crit) {
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                const float feswell = s1 * (fe_gm + (std::abs(s3) + s2 * cosdif) * ufric / usigtop);
                swdis(id, is) =
                    rhoaw * 16.0F * feswell * (spcsig(is) * spcsig(is)) * usigtop / grav;
            }
        });
    } else {
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                swdis(id, is) =
                    rhoaw * cdsv * 2.0F * kwave(is, 1) * math::sqrt(2.0F * nu_air * spcsig(is));
            }
        });
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            imatda(id, is) = imatda(id, is) + swdis(id, is);
            if constexpr (model::kRecordAdddis) {
                dissc1(id, is, 4) = dissc1(id, is, 4) + swdis(id, is);
            }
            if (testfl) {
                plswel(id, is, iptst) = -1.F * swdis(id, is);
            }
        }
    });
}

}  // namespace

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
                                 fortran::ArrayView<const float, 2> cgo, float cdsv) {
    sswell_ardhuin_body(m, spcsig, thetaw, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda,
                        spcdir, ufric, urmstop, grav, rhoaw, testfl, iptst, plswel, mdc, cgo, cdsv);
}
#endif

void sswell_ardhuin(model::Modules& m, fortran::ArrayView<const float, 1> spcsig, float thetaw,
                    fortran::ArrayView<const float, 2> kwave,
                    fortran::ArrayView<const int, 1> idcmin,
                    fortran::ArrayView<const int, 1> idcmax, int isstop,
                    fortran::ArrayView<float, 3> dissc1, float etot,
                    fortran::ArrayView<float, 2> imatda, fortran::ArrayView<const float, 2> spcdir,
                    float ufric, float urmstop, float grav, float rhoaw, bool testfl, int iptst,
                    fortran::ArrayView<float, 3> plswel, int mdc,
                    fortran::ArrayView<const float, 2> cgo, float cdsv) {
    sswell_ardhuin_body(m, spcsig, thetaw, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda,
                        spcdir, ufric, urmstop, grav, rhoaw, testfl, iptst, plswel, mdc, cgo, cdsv);
}

}  // namespace barracuda::swan
