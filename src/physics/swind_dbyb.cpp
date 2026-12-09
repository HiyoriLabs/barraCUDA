// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/swind_dbyb.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/calc_lfactor.hpp"

namespace barracuda::swan {

namespace {

// SWIND_DBYB for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swind_dbyb_body(M& m, fortran::Io& io, const float* spcsig_, float thetaw,
                                  const float* kwave_, const float* memsina_, float* memsinb_,
                                  const float* ac2_, float ufric, float wind10,
                                  const float* spcdir_, const bool* anywnd_, const float* cg_,
                                  float* zelen_) {
    auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, c3.icmax});
    const fortran::ArrayView<const float, 3> memsina(memsina_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 3> memsinb(memsinb_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> cg(cg_, {msc, c3.icmax});
    const fortran::ArrayView<float, 1> zelen(zelen_, {c3.mcgrd});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});
    const int kcgrd1 = c3.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIND_DBYB");
    }

    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);

    // The one-dimensional spectrum E(sigma). Here and below each frequency is
    // one iteration of a DO CONCURRENT, which sums over the directions in
    // SWAN's order.
    fortran::Automatic<float, 1> sigdens({msc});
    fortran::Automatic<float, 2> ktheta({msc, mdc});
    fortran::do_concurrent(1, msc, [&](int is) {
        sigdens(is) = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            sigdens(is) = sigdens(is) + spcsig(is) * ac2(id, is, kcgrd1);
            ktheta(is, id) = ac2(id, is, kcgrd1);
        }
        sigdens(is) = sigdens(is) * c3.ddir;
    });

    // K(sigma,theta), the spectrum over its largest value at each frequency.
    fortran::do_concurrent(1, msc, [&](int is) {
        float dmax = -1.0F;
        for (int id = 1; id <= mdc; ++id) {
            if (ktheta(is, id) > dmax) {
                dmax = ktheta(is, id);
            }
        }
        if (dmax == 0.0F) {
            dmax = 1.0F;
            for (int id = 1; id <= mdc; ++id) {
                ktheta(is, id) = 1.0F;
            }
        }
        for (int id = 1; id <= mdc; ++id) {
            ktheta(is, id) = ktheta(is, id) / dmax;
        }
    });

    // SQRT(Bn).
    fortran::Automatic<float, 1> sqrtbn({msc});
    fortran::do_concurrent(1, msc, [&](int is) {
        float ainv = 0.0F;
        for (int id = 1; id <= mdc; ++id) {
            ainv = ainv + ktheta(is, id) * c3.ddir;
        }
        const float anar = 1.0F / ainv;
        const float bn = ((anar * sigdens(is)) * fortran::powi<3>(kwave(is, 1))) * cg(is, 1);
        sqrtbn(is) = math::sqrt(bn);
    });

    float temp2 = 0.F;
    if (c3.true_u10) {
        temp2 = wind10;
    } else {
        temp2 = c3.wndscl * ufric;
    }
    fortran::Automatic<float, 2> s_in({mdc, msc}, 0.F);

    fortran::Automatic<float, 1> cinv({msc});
    fortran::do_concurrent(1, msc, [&](int is) {
        const float sigma = spcsig(is);
        cinv(is) = kwave(is, 1) / sigma;
        const float uoverc = temp2 * cinv(is);
        for (int id = 1; id <= mdc; ++id) {
            if (anywnd(id)) {
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                float temp4 = (uoverc * cosdif - 1.0F);
                // SdsBabanin.f90:622: maxss, 0. the source.
                temp4 = fortran::maxss(temp4, 0.0F);
                const float wpsi = temp4 * temp4;
                const float temp5 = ((10.0F * sqrtbn(is)) * wpsi) - 11.0F;
                const float temp6 = 1.0F + math::tanh(temp5);
                const float gdonel = 2.8F - temp6;
                const float gammad = (gdonel * sqrtbn(is)) * wpsi;
                const float swineb = (gammad * sigma) * c3.pwind(9);
                s_in(id, is) = (swineb * ac2(id, is, kcgrd1)) * spcsig(is);
            }
        }
    });

    // The stress of the linear input.
    float taux_linear = 0.0F;
    float tauy_linear = 0.0F;
    for (int is = 1; is <= msc; ++is) {
        const float cinv2 = kwave(is, 1) / spcsig(is);
        for (int id = 1; id <= mdc; ++id) {
            const float cth = spcdir(id, 2);
            const float sth = spcdir(id, 3);
            taux_linear = taux_linear +
                          ((((cth * memsina(id, is, kcgrd1)) * cinv2) * (spcsig(is) * spcsig(is))) *
                           c3.frintf) *
                              c3.ddir;
            tauy_linear = tauy_linear +
                          ((((sth * memsina(id, is, kcgrd1)) * cinv2) * (spcsig(is) * spcsig(is))) *
                           c3.frintf) *
                              c3.ddir;
        }
    }
    taux_linear = (taux_linear * c3.pwind(17)) * c3.grav;
    tauy_linear = (tauy_linear * c3.pwind(17)) * c3.grav;

    // CALC_LFACTOR can return early without setting ZE, which SWAN then stores
    // in ZELEN unset. The reference is built with -finit-local-zero, which
    // makes it zero, and the port starts ZE at zero to match.
    float ze = 0.F;
    calc_lfactor(
        m, io, taux_linear, tauy_linear, fortran::ArrayView<float, 1>(c3.rdfsin.data(), {100}),
        fortran::ArrayView<const float, 2>(s_in.data(), {mdc, msc}), ufric,
        fortran::ArrayView<const float, 1>(c3.pwind.data(), {model::Swcomm3::mwind}), c3.ddir,
        spcsig, c3.frintf, fortran::ArrayView<const float, 1>(cinv.data(), {msc}), c3.grav, wind10,
        m.swcomm4.testfl, spcdir, c3.vector_tau, c3.true_u10, ctw, stw, ze);

    zelen(kcgrd1) = ze;

    // Zieger's negative input against the wind, in every direction.
    if (c3.zieger) {
        fortran::do_concurrent(1, msc, [&](int is) {
            const float sigma = spcsig(is);
            cinv(is) = kwave(is, 1) / sigma;
            const float uoverc = temp2 * cinv(is);
            for (int id = 1; id <= mdc; ++id) {
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                float temp4 = (uoverc * cosdif - 1.0F);
                // SdsBabanin.f90:695: minss, 0. the source.
                temp4 = fortran::minss(temp4, 0.0F);
                const float wpsi = temp4 * temp4;
                const float temp5 = ((10.0F * sqrtbn(is)) * wpsi) - 11.0F;
                const float temp6 = 1.0F + math::tanh(temp5);
                const float gdonel = 2.8F - temp6;
                const float gammad = (gdonel * sqrtbn(is)) * wpsi;
                const float swineb = (gammad * sigma) * c3.pwind(9);
                s_in(id, is) =
                    s_in(id, is) - ((swineb * ac2(id, is, kcgrd1)) * spcsig(is)) * c3.rdcoef;
            }
        });
    }

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        s_in(id, is) = s_in(id, is) * c3.rdfsin(is);
        memsinb(id, is, kcgrd1) = s_in(id, is) / spcsig(is);
    });

    if (m.ocpcomm4.itest >= 80 && m.swcomm4.testfl) {
        const int prtest = m.ocpcomm4.prtest;
        io.write(prtest, "(' SWIND_DBYB: POINT  THETAW        :',I5,E12.4)")
            << kcgrd1 << (thetaw * 180.F) / c3.pi;
        io.write(prtest,
                 "(' SWIND_DBYB: TEMP2 UFRC     :',3E12.4, /, "
                 "'  IS ID1 ID2       Wind source term')")
            << temp2 << ufric;
        for (int is = 1; is <= msc; ++is) {
            auto write = io.write(prtest, "(3I4, 600e12.4)");
            write << is << 1 << mdc;
            for (int id = 1; id <= mdc; ++id) {
                write << memsinb(id, is, kcgrd1);
            }
        }
        io.write(prtest, "*");
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swind_dbyb(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                             const float* kwave_, const float* memsina_, float* memsinb_,
                             const float* ac2_, float ufric, float wind10, const float* spcdir_,
                             const bool* anywnd_, const float* cg_, float* zelen_) {
    swind_dbyb_body(m, io, spcsig_, thetaw, kwave_, memsina_, memsinb_, ac2_, ufric, wind10,
                    spcdir_, anywnd_, cg_, zelen_);
}
#endif

void swind_dbyb(model::Modules& m, fortran::Io& io, const float* spcsig_, float thetaw,
                const float* kwave_, const float* memsina_, float* memsinb_, const float* ac2_,
                float ufric, float wind10, const float* spcdir_, const bool* anywnd_,
                const float* cg_, float* zelen_) {
    swind_dbyb_body(m, io, spcsig_, thetaw, kwave_, memsina_, memsinb_, ac2_, ufric, wind10,
                    spcdir_, anywnd_, cg_, zelen_);
}

}  // namespace barracuda::swan
