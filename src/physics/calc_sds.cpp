// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/calc_sds.hpp"

#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void integrate_body(M& /*m*/, float& ansnum, fortran::ArrayView<const float, 1> x,
                                 fortran::ArrayView<const float, 1> y, int np);

// CALC_SDS for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void calc_sds_body(M& m, int nfreq, fortran::ArrayView<const float, 1> edens,
                                fortran::ArrayView<const float, 1> f,
                                fortran::ArrayView<float, 1> kds,
                                fortran::ArrayView<const float, 1> /*anar_in*/, bool /*testfl*/,
                                fortran::ArrayView<const float, 2> kwave,
                                fortran::ArrayView<const float, 2> cg) {
    const auto& c3 = m.swcomm3;
    fortran::Automatic<float, 1> xff({nfreq});
    fortran::Automatic<float, 1> ndedens({nfreq});
    fortran::Automatic<float, 1> dedens({nfreq});
    fortran::Automatic<float, 1> edenst({nfreq});
    fortran::Automatic<float, 1> t1({nfreq});
    fortran::Automatic<float, 1> t2({nfreq});
    fortran::Automatic<float, 1> anar({nfreq});
    fortran::Automatic<float, 1> adf({nfreq});

    // SWAN's whole-array statements and loops over the frequencies, each a
    // DO CONCURRENT.
    const auto each = [nfreq](auto&& body) { fortran::do_concurrent(1, nfreq, body); };

    // Bnt of Babanin et al. (2007).
    const float bnt = 0.035F * 0.035F;
    each([&](int is) { anar(is) = 1.0F; });
    const float ctmp1 = 2.0F * c3.pi * bnt;
    each([&](int is) { edenst(is) = ctmp1 / (cg(is, 1) * fortran::powi<3>(kwave(is, 1))); });
    each([&](int is) { dedens(is) = edens(is) - edenst(is); });
    // SdsBabanin.f90:195: maxss, 0. the source.
    each([&](int is) { dedens(is) = fortran::maxss(dedens(is), 0.0F); });
    const float elim = 0.0F;
    if (c3.upwards) {
        each([&](int is) { ndedens(is) = dedens(is) / edenst(is); });
    } else {
        each([&](int is) {
            if (edens(is) > elim) {
                ndedens(is) = dedens(is) / edens(is);
            } else {
                ndedens(is) = 0.0F;
            }
        });
    }
    // SdsBabanin.f90:219: maxss, 0. the source.
    each([&](int is) { ndedens(is) = fortran::maxss(ndedens(is), 0.0F); });
    each([&](int is) { t1(is) = c3.a1sds * f(is) * anar(is) * math::pow(ndedens(is), c3.p1sds); });
    if (c3.a2sds > 0.F) {
        each([&](int is) { xff(is) = 0.0F; });
        // SWAN sets XFF(1:IS) and ADF(1:IS) again for each IS, to the same
        // values, before INTEGRATE reads them; setting each once first gives
        // INTEGRATE the same values, and each frequency its own integral.
        each([&](int ii) {
            xff(ii) = f(ii);
            adf(ii) = anar(ii) * math::pow(ndedens(ii), c3.p2sds);
        });
        const fortran::ArrayView<const float, 1> xff_in(xff.data(), {nfreq});
        const fortran::ArrayView<const float, 1> adf_in(adf.data(), {nfreq});
        each([&](int is) {
            float asum = 0.0F;
            integrate_body(m, asum, xff_in, adf_in, is);
            t2(is) = c3.a2sds * asum;
        });
    } else {
        each([&](int is) { t2(is) = 0.F; });
    }
    // SdsBabanin.f90:253: maxss, 0. the source.
    each([&](int is) { t1(is) = fortran::maxss(t1(is), 0.0F); });
    if (c3.a2sds > 0.F) {
        // SdsBabanin.f90:255: maxss, 0. the source.
        each([&](int is) { t2(is) = fortran::maxss(t2(is), 0.0F); });
        each([&](int is) { kds(is) = t1(is) + t2(is); });
    } else {
        each([&](int is) { kds(is) = t1(is); });
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void calc_sds(model::Sweep& m, int nfreq, fortran::ArrayView<const float, 1> edens,
                           fortran::ArrayView<const float, 1> f, fortran::ArrayView<float, 1> kds,
                           fortran::ArrayView<const float, 1> anar_in, bool testfl,
                           fortran::ArrayView<const float, 2> kwave,
                           fortran::ArrayView<const float, 2> cg) {
    calc_sds_body(m, nfreq, edens, f, kds, anar_in, testfl, kwave, cg);
}
#endif

void calc_sds(model::Modules& m, int nfreq, fortran::ArrayView<const float, 1> edens,
              fortran::ArrayView<const float, 1> f, fortran::ArrayView<float, 1> kds,
              fortran::ArrayView<const float, 1> anar_in, bool testfl,
              fortran::ArrayView<const float, 2> kwave, fortran::ArrayView<const float, 2> cg) {
    calc_sds_body(m, nfreq, edens, f, kds, anar_in, testfl, kwave, cg);
}

namespace {

// INTEGRATE for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void integrate_body(M& /*m*/, float& ansnum, fortran::ArrayView<const float, 1> x,
                                 fortran::ArrayView<const float, 1> y, int np) {
    ansnum = 0.0F;
    for (int i = 1; i <= np - 1; ++i) {
        ansnum = ansnum + 0.5F * (y(i) + y(i + 1)) * (x(i + 1) - x(i));
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void integrate(model::Sweep& m, float& ansnum, fortran::ArrayView<const float, 1> x,
                            fortran::ArrayView<const float, 1> y, int np) {
    integrate_body(m, ansnum, x, y, np);
}
#endif

void integrate(model::Modules& m, float& ansnum, fortran::ArrayView<const float, 1> x,
               fortran::ArrayView<const float, 1> y, int np) {
    integrate_body(m, ansnum, x, y, np);
}

}  // namespace barracuda::swan
