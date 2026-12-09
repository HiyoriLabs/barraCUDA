// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swsnl8.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWSNL8 for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swsnl8_body(M& m, fortran::Io& io, const int* wwint_, float* ue_, float* sa1_,
                              float* sa2_, const float* spcsig_, float snlc1, float dal1,
                              float dal2, float dal3, float* sfnl_, const float* dep2_,
                              const float* ac2_, float kmespc, float* memnl4_, float fachfr) {
    const auto& c3 = m.swcomm3;
    const auto af11 = fortran::view(m.m_snl4.af11);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::Bounds s4(c3.msc4mi, c3.msc4ma);
    const fortran::Bounds d4(c3.mdc4mi, c3.mdc4ma);
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 3> memnl4(memnl4_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> sa1(sa1_, {s4, d4});
    const fortran::ArrayView<float, 2> sa2(sa2_, {s4, d4});
    const fortran::ArrayView<float, 2> sfnl(sfnl_, {s4, d4});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<float, 2> ue(ue_, {s4, d4});
    const fortran::ArrayView<const int, 1> wwint(wwint_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const int kcgrd1 = c3.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSNL8");
    }

    const int ishgh = wwint(10);
    const int isclw = wwint(11);
    const int ischg = wwint(12);
    const int idlow = wwint(13);
    const int idhgh = wwint(14);
    const int idpp = wwint(21);
    const int idmm = wwint(22);
    const int ispp = wwint(23);
    const int ismm = wwint(24);

    const float snlcs1 = c3.pquad(3);
    const float snlcs2 = c3.pquad(4);
    const float snlcs3 = c3.pquad(5);
    // swancom4.f:2576: maxss, 0.5 the source; 2577: maxss, -1.E15 the source.
    const float x = fortran::maxss(0.75F * dep2(kcgrd1) * kmespc, 0.5F);
    const float x2 = fortran::maxss(snlcs3 * x, -1.E15F);
    const float cons = snlc1 * (1.F + snlcs1 / x * (1.F - snlcs2 * x) * math::exp(x2));
    const float jacobi = 2.F * c3.pi;

    // Here and below each element of the work arrays, or each direction's
    // tail, is one iteration of a DO CONCURRENT, in SWAN's order on the host.
    // On a sector of fewer directions than UE reaches below the first,
    // MAX(IDM1,IDP1), MOD leaves ID at 0 or less, and gfortran reads
    // AC2(ID,IS,KCGRD(1)) as element ID+(IS-1)*MDC of the point's spectrum:
    // the previous frequency's last directions, or at the first frequency the
    // previous point's, inside AC2 as KCGRD(1) is at least 2.
    const float* const spectrum = ac2_ + (static_cast<fortran::Index>(kcgrd1 - 1) * mdc * msc);
    fortran::do_concurrent(1, msc, idlow, idhgh, [&](int is, int iddum) {
        const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
        const fortran::Index element = id + (static_cast<fortran::Index>(is - 1) * mdc);
        ue(is, iddum) = spectrum[element - 1] * spcsig(is) * jacobi;
    });

    // The tail beyond the highest frequency, each frequency from the one
    // below.
    fortran::do_concurrent(idlow, idhgh, [&](int id) {
        for (int is = msc + 1; is <= ishgh; ++is) {
            ue(is, id) = ue(is - 1, id) * fachfr;
        }
    });

    fortran::do_concurrent(isclw, ischg, 1, mdc, [&](int is, int id) {
        const float e00 = ue(is, id);
        const float ep1 = ue(is + ispp, id + idpp);
        const float em1 = ue(is + ismm, id - idmm);
        const float ep2 = ue(is + ispp, id - idpp);
        const float em2 = ue(is + ismm, id + idmm);
        const float factor = cons * af11(is) * c3.pquad(2) * e00;
        const float sa1a = e00 * (ep1 * dal1 + em1 * dal2);
        const float sa1b = sa1a - ep1 * em1 * dal3;
        const float sa2a = e00 * (ep2 * dal1 + em2 * dal2);
        const float sa2b = sa2a - ep2 * em2 * dal3;
        sa1(is, id) = factor * sa1b;
        sa2(is, id) = factor * sa2b;
    });

    // Fold the interactions to the side angles; theta is periodic. The
    // directions in turn, since with few directions an end copied may be
    // copied again.
    for (int id = 1; id <= idhgh - mdc; ++id) {
        const int id0 = 1 - id;
        fortran::do_concurrent(isclw, ischg, [&](int is) {
            sa1(is, mdc + id) = sa1(is, id);
            sa2(is, mdc + id) = sa2(is, id);
            sa1(is, id0) = sa1(is, mdc + id0);
            sa2(is, id0) = sa2(is, mdc + id0);
        });
    }

    fortran::do_concurrent(1, mdc, 1, msc, [&](int j, int i) {
        const float sigpi = spcsig(i) * jacobi;
        sfnl(i, j) = -(2.F * (sa1(i, j) + sa2(i, j))) +
                     (sa1(i - ispp, j - idpp) + sa2(i - ispp, j + idpp)) +
                     (sa1(i - ismm, j + idmm) + sa2(i - ismm, j - idmm));
        memnl4(j, i, kcgrd1) = sfnl(i, j) / sigpi;
    });

    if (m.ocpcomm4.itest >= 150 && m.swcomm4.testfl) {
        for (int i = 1; i <= msc; ++i) {
            for (int j = 1; j <= mdc; ++j) {
                io.write(m.ocpcomm4.printf, "(' I J MEMNL() SFNL() SPCSIG:',2I4,3E12.4)")
                    << i << j << memnl4(j, i, kcgrd1) << sfnl(i, j) << spcsig(i);
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swsnl8(model::Sweep& m, fortran::Io& io, const int* wwint_, float* ue_,
                         float* sa1_, float* sa2_, const float* spcsig_, float snlc1, float dal1,
                         float dal2, float dal3, float* sfnl_, const float* dep2_,
                         const float* ac2_, float kmespc, float* memnl4_, float fachfr) {
    swsnl8_body(m, io, wwint_, ue_, sa1_, sa2_, spcsig_, snlc1, dal1, dal2, dal3, sfnl_, dep2_,
                ac2_, kmespc, memnl4_, fachfr);
}
#endif

void swsnl8(model::Modules& m, fortran::Io& io, const int* wwint_, float* ue_, float* sa1_,
            float* sa2_, const float* spcsig_, float snlc1, float dal1, float dal2, float dal3,
            float* sfnl_, const float* dep2_, const float* ac2_, float kmespc, float* memnl4_,
            float fachfr) {
    swsnl8_body(m, io, wwint_, ue_, sa1_, sa2_, spcsig_, snlc1, dal1, dal2, dal3, sfnl_, dep2_,
                ac2_, kmespc, memnl4_, fachfr);
}

}  // namespace barracuda::swan
