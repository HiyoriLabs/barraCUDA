// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swsnl4.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWSNL4 for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swsnl4_body(M& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
                              const float* spcsig_, float snlc1, float dal1, float dal2, float dal3,
                              const float* dep2_, const float* ac2_, float kmespc, float* memnl4_,
                              float fachfr, int idia) {
    const auto& c3 = m.swcomm3;
    const auto af11 = fortran::view(m.m_snl4.af11);
    const auto cnl4_1 = fortran::view(m.m_snl4.cnl4_1);
    const auto cnl4_2 = fortran::view(m.m_snl4.cnl4_2);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::Bounds s4(c3.msc4mi, c3.msc4ma);
    const fortran::Bounds d4(c3.mdc4mi, c3.mdc4ma);
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 3> memnl4(memnl4_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> wwawg(wwawg_,
                                                   {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const int, 1> wwint(wwint_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const int kcgrd1 = c3.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSNL4");
    }

    fortran::Automatic<float, 2> sa1({s4, d4});
    fortran::Automatic<float, 2> sa2({s4, d4});
    fortran::Automatic<float, 2> sfnl({s4, d4});
    fortran::Automatic<float, 2> ue({s4, d4});

    const int idp = wwint(1);
    const int idp1 = wwint(2);
    const int idm = wwint(3);
    const int idm1 = wwint(4);
    const int isp = wwint(5);
    const int isp1 = wwint(6);
    const int ism = wwint(7);
    const int ism1 = wwint(8);
    const int islow = wwint(9);
    const int ishgh = wwint(10);
    const int isclw = wwint(11);
    const int ischg = wwint(12);
    const int idlow = wwint(13);
    const int idhgh = wwint(14);

    const float awg1 = wwawg(1);
    const float awg2 = wwawg(2);
    const float awg3 = wwawg(3);
    const float awg4 = wwawg(4);
    const float awg5 = wwawg(5);
    const float awg6 = wwawg(6);
    const float awg7 = wwawg(7);
    const float awg8 = wwawg(8);

    // Here and below each element of the work arrays is one iteration of a
    // DO CONCURRENT, in SWAN's order on the host.
    fortran::do_concurrent(c3.msc4mi, c3.msc4ma, c3.mdc4mi, c3.mdc4ma, [&](int is, int id) {
        ue(is, id) = 0.F;
        sa1(is, id) = 0.F;
        sa2(is, id) = 0.F;
        sfnl(is, id) = 0.F;
    });

    const float snlcs1 = c3.pquad(3);
    const float snlcs2 = c3.pquad(4);
    const float snlcs3 = c3.pquad(5);
    // swancom4.f:2224: maxss, 0.5 the source; 2225: maxss, -1.E15 the source.
    const float x = fortran::maxss(0.75F * dep2(kcgrd1) * kmespc, 0.5F);
    const float x2 = fortran::maxss(snlcs3 * x, -1.E15F);
    const float cons = snlc1 * (1.F + snlcs1 / x * (1.F - snlcs2 * x) * math::exp(x2));
    const float jacobi = 2.F * c3.pi;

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
    for (int is = msc + 1; is <= ishgh; ++is) {
        fortran::do_concurrent(idlow, idhgh, [&](int id) { ue(is, id) = ue(is - 1, id) * fachfr; });
    }

    fortran::do_concurrent(1, mdc, isclw, ischg, [&](int id, int is) {
        const float e00 = ue(is, id);
        const float ep1 = awg1 * ue(is + isp1, id + idp1) + awg2 * ue(is + isp1, id + idp) +
                          awg3 * ue(is + isp, id + idp1) + awg4 * ue(is + isp, id + idp);
        const float em1 = awg5 * ue(is + ism1, id - idm1) + awg6 * ue(is + ism1, id - idm) +
                          awg7 * ue(is + ism, id - idm1) + awg8 * ue(is + ism, id - idm);
        const float ep2 = awg1 * ue(is + isp1, id - idp1) + awg2 * ue(is + isp1, id - idp) +
                          awg3 * ue(is + isp, id - idp1) + awg4 * ue(is + isp, id - idp);
        const float em2 = awg5 * ue(is + ism1, id + idm1) + awg6 * ue(is + ism1, id + idm) +
                          awg7 * ue(is + ism, id + idm1) + awg8 * ue(is + ism, id + idm);
        const float factor = cons * af11(is) * e00;
        const float sa1a = e00 * (ep1 * dal1 + em1 * dal2) * cnl4_1(idia);
        const float sa1b = sa1a - ep1 * em1 * dal3 * cnl4_2(idia);
        const float sa2a = e00 * (ep2 * dal1 + em2 * dal2) * cnl4_1(idia);
        const float sa2b = sa2a - ep2 * em2 * dal3 * cnl4_2(idia);
        sa1(is, id) = factor * sa1b;
        sa2(is, id) = factor * sa2b;

        if (itest >= 100 && testfl) {
            io.write(printf_, "(' E00 EP1 EM1 EP2 EM2  :',5E11.4)")
                << e00 << ep1 << em1 << ep2 << em2;
            io.write(printf_, "(' SA1A SA1B SA2A SA2B  :',4E11.4)") << sa1a << sa1b << sa2a << sa2b;
            io.write(printf_, "(' IS ID SA1() SA2()    :',2I4,2E12.4)")
                << is << id << sa1(is, id) << sa2(is, id);
            io.write(printf_, "(' FACTOR JACOBI        : ',2E12.4)") << factor << jacobi;
        }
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

    // Each configuration adds to the point's source term in turn, in
    // SWAN's order of the lambdas.
    const float fac = 1.F;
    fortran::do_concurrent(1, mdc, 1, msc, [&](int j, int i) {
        const float sigpi = spcsig(i) * jacobi;
        sfnl(i, j) = -(2.F * (sa1(i, j) + sa2(i, j))) +
                     awg1 * (sa1(i - isp1, j - idp1) + sa2(i - isp1, j + idp1)) +
                     awg2 * (sa1(i - isp1, j - idp) + sa2(i - isp1, j + idp)) +
                     awg3 * (sa1(i - isp, j - idp1) + sa2(i - isp, j + idp1)) +
                     awg4 * (sa1(i - isp, j - idp) + sa2(i - isp, j + idp)) +
                     awg5 * (sa1(i - ism1, j + idm1) + sa2(i - ism1, j - idm1)) +
                     awg6 * (sa1(i - ism1, j + idm) + sa2(i - ism1, j - idm)) +
                     awg7 * (sa1(i - ism, j + idm1) + sa2(i - ism, j - idm1)) +
                     awg8 * (sa1(i - ism, j + idm) + sa2(i - ism, j - idm));
        if (idia == 1) {
            memnl4(j, i, kcgrd1) = fac * sfnl(i, j) / sigpi;
        } else {
            memnl4(j, i, kcgrd1) = memnl4(j, i, kcgrd1) + fac * sfnl(i, j) / sigpi;
        }
    });

    if (itest >= 50 && testfl) {
        io.write(printf_, "*");
        io.write(printf_, "*") << " SWSNL4 subroutine ";
        io.write(printf_, "(' IDP IDP1 IDM IDM1     :',4I5)") << idp << idp1 << idm << idm1;
        io.write(printf_, "(' ISP ISP1 ISM ISM1     :',4I5)") << isp << isp1 << ism << ism1;
        io.write(printf_, "(' ISLOW ISHG IDLOW IDHG :',4I5)") << islow << ishgh << idlow << idhgh;
        io.write(printf_, "(' ICLW ICHG JACOBI      :',2I5,E12.4)") << isclw << ischg << jacobi;
        io.write(printf_, "(' AWG1 AWG2 AWG3 AWG4   :',4E12.4)") << awg1 << awg2 << awg3 << awg4;
        io.write(printf_, "(' AWG5 AWG6 AWG7 AWG8   :',4E12.4)") << awg5 << awg6 << awg7 << awg8;
        io.write(printf_, "(' S4MI S4MA D4MI D4MA   :',4I6)")
            << c3.msc4mi << c3.msc4ma << c3.mdc4mi << c3.mdc4ma;
        io.write(printf_, "(' SNLC1  X  X2  CONS    :',4E12.4)") << snlc1 << x << x2 << cons;
        io.write(printf_, "(' DEPTH KMESPC FACHFR PI:',4E12.4)")
            << dep2(kcgrd1) << kmespc << fachfr << c3.pi;
        io.write(printf_, "*");
        if (itest >= 150) {
            for (int i = 1; i <= msc; ++i) {
                for (int j = 1; j <= mdc; ++j) {
                    io.write(printf_, "(' I J MEMNL() SFNL() SPCSIG:',2I4,3E12.4)")
                        << i << j << memnl4(j, i, kcgrd1) << sfnl(i, j) << spcsig(i);
                }
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
// Out of line, as the other routines of SOURCE's that few runs reach, so that
// on a device its four work arrays' indexing doesn't weigh on the sweep's own
// registers.
__attribute__((noinline)) BARRACUDA_HD void swsnl4(model::Sweep& m, fortran::Io& io,
                                                   const int* wwint_, const float* wwawg_,
                                                   const float* spcsig_, float snlc1, float dal1,
                                                   float dal2, float dal3, const float* dep2_,
                                                   const float* ac2_, float kmespc, float* memnl4_,
                                                   float fachfr, int idia, int /*iter*/) {
    swsnl4_body(m, io, wwint_, wwawg_, spcsig_, snlc1, dal1, dal2, dal3, dep2_, ac2_, kmespc,
                memnl4_, fachfr, idia);
}
#endif

void swsnl4(model::Modules& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
            const float* spcsig_, float snlc1, float dal1, float dal2, float dal3,
            const float* dep2_, const float* ac2_, float kmespc, float* memnl4_, float fachfr,
            int idia, int /*iter*/) {
    swsnl4_body(m, io, wwint_, wwawg_, spcsig_, snlc1, dal1, dal2, dal3, dep2_, ac2_, kmespc,
                memnl4_, fachfr, idia);
}

}  // namespace barracuda::swan
