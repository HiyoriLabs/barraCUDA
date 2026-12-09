// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/sswell_zieger.hpp"

#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SSWELL_ZIEGER for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void sswell_zieger_body(
    M& m, fortran::ArrayView<const float, 1> spcsig, fortran::ArrayView<const float, 2> kwave,
    fortran::ArrayView<const float, 3> ac2, fortran::ArrayView<const float, 2> cg, int isstop,
    fortran::ArrayView<const int, 1> idcmin, fortran::ArrayView<const int, 1> idcmax, int mdc,
    fortran::ArrayView<float, 3> dissc1, fortran::ArrayView<float, 2> imatda, bool testfl,
    int iptst, fortran::ArrayView<float, 3> plswel) {
    const auto& c3 = m.swcomm3;
    const int msc = c3.msc;
    const int kcgrd1 = c3.kcgrd(1);

    // ktheta is like D(theta), except that its maximum at each frequency is 1.
    fortran::Automatic<float, 2> ktheta({msc, mdc});
    fortran::Automatic<float, 1> anar({msc});
    fortran::Automatic<float, 1> sigdens({msc});
    fortran::Automatic<float, 1> sqrtbn({msc});
    // S_swell / E(f,theta).
    fortran::Automatic<float, 1> swdis({isstop});

    // The 1D spectrum E(sigma). Here and below each frequency is one iteration
    // of a DO CONCURRENT, which runs over the directions in SWAN's order.
    fortran::do_concurrent(1, msc, [&](int is) {
        sigdens(is) = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            sigdens(is) = sigdens(is) + spcsig(is) * ac2(id, is, kcgrd1);
            ktheta(is, id) = ac2(id, is, kcgrd1);
        }
        sigdens(is) = sigdens(is) * c3.ddir;
    });

    // K(sigma,theta).
    fortran::do_concurrent(1, msc, [&](int is) {
        float dmax = -1.0F;
        for (int id = 1; id <= mdc; ++id) {
            if (ktheta(is, id) > dmax) {
                dmax = ktheta(is, id);
            }
        }
        if (dmax == 0.0F) {
            // A fix for frequencies, usually the first two or so, that are empty.
            dmax = 1.0F;
            for (int id = 1; id <= mdc; ++id) {
                ktheta(is, id) = 1.0F;
            }
        }
        for (int id = 1; id <= mdc; ++id) {
            ktheta(is, id) = ktheta(is, id) / dmax;
        }
    });

    // sqrt(Bn(sigma)).
    fortran::do_concurrent(1, msc, [&](int is) {
        float ainv = 0.0F;
        for (int id = 1; id <= mdc; ++id) {
            ainv = ainv + ktheta(is, id) * c3.ddir;
        }
        anar(is) = 1.0F / ainv;
        const float bn = anar(is) * sigdens(is) * fortran::powi<3>(kwave(is, 1)) * cg(is, 1);
        sqrtbn(is) = math::sqrt(bn);
    });

    // Zieger et al. (2015) eq. 23, without the steepness-dependent B1 of eq. 28.
    fortran::do_concurrent(
        1, isstop, [&](int is) { swdis(is) = 2.0F * c3.b1z * spcsig(is) * sqrtbn(is) / 3.0F; });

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
BARRACUDA_HD void sswell_zieger(model::Sweep& m, fortran::ArrayView<const float, 1> spcsig,
                                fortran::ArrayView<const float, 2> kwave,
                                fortran::ArrayView<const float, 3> ac2,
                                fortran::ArrayView<const float, 2> cg, int isstop,
                                fortran::ArrayView<const int, 1> idcmin,
                                fortran::ArrayView<const int, 1> idcmax, int mdc,
                                fortran::ArrayView<float, 3> dissc1,
                                fortran::ArrayView<float, 2> imatda, bool testfl, int iptst,
                                fortran::ArrayView<float, 3> plswel) {
    sswell_zieger_body(m, spcsig, kwave, ac2, cg, isstop, idcmin, idcmax, mdc, dissc1, imatda,
                       testfl, iptst, plswel);
}
#endif

void sswell_zieger(model::Modules& m, fortran::ArrayView<const float, 1> spcsig,
                   fortran::ArrayView<const float, 2> kwave, fortran::ArrayView<const float, 3> ac2,
                   fortran::ArrayView<const float, 2> cg, int isstop,
                   fortran::ArrayView<const int, 1> idcmin, fortran::ArrayView<const int, 1> idcmax,
                   int mdc, fortran::ArrayView<float, 3> dissc1,
                   fortran::ArrayView<float, 2> imatda, bool testfl, int iptst,
                   fortran::ArrayView<float, 3> plswel) {
    sswell_zieger_body(m, spcsig, kwave, ac2, cg, isstop, idcmin, idcmax, mdc, dissc1, imatda,
                       testfl, iptst, plswel);
}

}  // namespace barracuda::swan
