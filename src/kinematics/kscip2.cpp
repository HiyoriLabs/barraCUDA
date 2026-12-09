// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "kinematics/kscip2.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "kinematics/ng.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// NG for the module type M, from DO CONCURRENT's body, which is code of the
// host and the device and so can't call NG's host overload itself. nvcc makes
// no device code of the host's instance, whose call it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void ng_for(M& m, fortran::Io& io, float sigma, float h_wdepth, float dtilde,
                         float zeta, float sbltm, float gamma, float wk, float& wkdr, float& diss) {
    ng(m, io, sigma, h_wdepth, dtilde, zeta, sbltm, gamma, wk, wkdr, diss);
}

// KSCIP2 for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void kscip2_body(M& m, fortran::Io& io, int mmt, const float* sig_, float d, float* k_,
                              float* cg_, float* n_, float* nd_, float* dmw_, float dm) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "KSCIP2");
    }
    const fortran::ArrayView<const float, 1> sig(sig_, {mmt});
    const fortran::ArrayView<float, 1> k(k_, {mmt});
    const fortran::ArrayView<float, 1> cg(cg_, {mmt});
    const fortran::ArrayView<float, 1> n(n_, {mmt});
    const fortran::ArrayView<float, 1> nd(nd_, {mmt});
    const fortran::ArrayView<float, 1> dmw(dmw_, {mmt});
    const auto& pmud = m.swcomm3.pmud;

    const float rhom = pmud(2);
    const float kinvism = pmud(3);
    const float rhow = pmud(4);
    const float kinvisw = pmud(5);
    const float zeta = math::sqrt(kinvism / kinvisw);
    const float gamma = rhow / rhom;
    // The frequencies at once: each replaces its own K, and writes its own
    // CG, N, ND and DMW.
    fortran::do_concurrent(1, mmt, [&](int is) {
        float knd = k(is) * d;
        if (knd < 10.F && dm > 1.E-5F) {
            const float sbltm = math::sqrt((2.F * kinvism) / sig(is));
            const float dtilde = dm / sbltm;
            float kmud = 0.F;
            ng_for(m, io, sig(is), d, dtilde, zeta, sbltm, gamma, k(is), kmud, dmw(is));
            k(is) = kmud;
            knd = k(is) * d;
            float fac1 = 0.F;
            if (knd < 35.F) {
                fac1 = (2.F * knd) / math::sinh(2.F * knd);
            } else {
                fac1 = 2.E-30F * knd;
            }
            n(is) = 0.5F * (1.F + fac1);
            const float c = sig(is) / k(is);
            cg(is) = n(is) * c;
            float fac2 = (sig(is) * c) / m.swcomm3.grav;
            const float fac3 = (2.F * fac2) / (1.F + fac2 * fac2);
            fac2 = -((k(is) * (2.F * n(is) - 1.F)) / ((2.F * d) * n(is)));
            nd(is) = fac1 * (((0.5F / d) - (k(is) / fac3)) + fac2 * ((0.5F / k(is)) - (d / fac3)));
        } else {
            dmw(is) = 0.F;
        }
    });
}

}  // namespace

BARRACUDA_HD void kscip2(model::Sweep& m, fortran::Io& io, int mmt, const float* sig_, float d,
                         float* k_, float* cg_, float* n_, float* nd_, float* dmw_, float dm) {
    kscip2_body(m, io, mmt, sig_, d, k_, cg_, n_, nd_, dmw_, dm);
}

void kscip2(model::Modules& m, fortran::Io& io, int mmt, const float* sig_, float d, float* k_,
            float* cg_, float* n_, float* nd_, float* dmw_, float dm) {
    kscip2_body(m, io, mmt, sig_, d, k_, cg_, n_, nd_, dmw_, dm);
}

}  // namespace barracuda::swan
