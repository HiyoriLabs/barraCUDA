// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swsnl1.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWSNL1 for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swsnl1_body(M& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
                              const float* wwswg_, const int* idcmin_, const int* idcmax_,
                              float* ue_, float* sa1_, float* sa2_, float* da1c_, float* da1p_,
                              float* da1m_, float* da2c_, float* da2p_, float* da2m_,
                              const float* spcsig_, float snlc1, float kmespc, float fachfr,
                              int isstop, float dal1, float dal2, float dal3, float* sfnl_,
                              float* dsnl_, const float* dep2_, const float* ac2_, float* imatda_,
                              float* imatra_, float* plnl4s_, float* plnl4d_, int iddlow,
                              int iddtop, float* redc0_, float* redc1_) {
    const auto& c3 = m.swcomm3;
    const auto af11 = fortran::view(m.m_snl4.af11);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::Bounds s4(c3.msc4mi, c3.msc4ma);
    const fortran::Bounds d4(c3.mdc4mi, c3.mdc4ma);
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 2> ue(ue_, {s4, d4});
    const fortran::ArrayView<float, 2> sa1(sa1_, {s4, d4});
    const fortran::ArrayView<float, 2> sa2(sa2_, {s4, d4});
    const fortran::ArrayView<float, 2> da1c(da1c_, {s4, d4});
    const fortran::ArrayView<float, 2> da1p(da1p_, {s4, d4});
    const fortran::ArrayView<float, 2> da1m(da1m_, {s4, d4});
    const fortran::ArrayView<float, 2> da2c(da2c_, {s4, d4});
    const fortran::ArrayView<float, 2> da2p(da2p_, {s4, d4});
    const fortran::ArrayView<float, 2> da2m(da2m_, {s4, d4});
    const fortran::ArrayView<float, 2> sfnl(sfnl_, {s4, d4});
    const fortran::ArrayView<float, 2> dsnl(dsnl_, {s4, d4});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> plnl4s(plnl4s_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<float, 3> plnl4d(plnl4d_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 1> wwawg(wwawg_,
                                                   {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const float, 1> wwswg(wwswg_,
                                                   {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, model::Swcomm3::mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, model::Swcomm3::mreds});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> wwint(wwint_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const int kcgrd1 = c3.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int iptst = m.swcomm4.iptst;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSNL1");
    }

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

    const float swg1 = wwswg(1);
    const float swg2 = wwswg(2);
    const float swg3 = wwswg(3);
    const float swg4 = wwswg(4);
    const float swg5 = wwswg(5);
    const float swg6 = wwswg(6);
    const float swg7 = wwswg(7);
    const float swg8 = wwswg(8);

    // Here and below each element of the work arrays is one iteration of a
    // DO CONCURRENT, in SWAN's order on the host, and each frequency's source
    // term one of the last.
    fortran::do_concurrent(c3.msc4mi, c3.msc4ma, c3.mdc4mi, c3.mdc4ma, [&](int is, int id) {
        ue(is, id) = 0.F;
        sa1(is, id) = 0.F;
        sa2(is, id) = 0.F;
        sfnl(is, id) = 0.F;
        da1c(is, id) = 0.F;
        da1p(is, id) = 0.F;
        da1m(is, id) = 0.F;
        da2c(is, id) = 0.F;
        da2p(is, id) = 0.F;
        da2m(is, id) = 0.F;
        dsnl(is, id) = 0.F;
    });

    const float snlcs1 = c3.pquad(3);
    const float snlcs2 = c3.pquad(4);
    const float snlcs3 = c3.pquad(5);
    // swancom4.f:974: maxss, 0.5 the source; 975: maxss, -1.E15 the source.
    const float x = fortran::maxss(0.75F * dep2(kcgrd1) * kmespc, 0.5F);
    const float x2 = fortran::maxss(snlcs3 * x, -1.E15F);
    const float cons = snlc1 * (1.F + snlcs1 / x * (1.F - snlcs2 * x) * math::exp(x2));
    const float jacobi = 2.F * c3.pi;

    // On the full circle the interactions wrap around; on a sector they are
    // computed for directions reaching iiid beyond it.
    int idclow = 0;
    int idchgh = 0;
    int iiid = 0;
    bool percir = false;
    if (iddlow == 1 && iddtop == mdc) {
        idclow = 1;
        idchgh = mdc;
        iiid = 0;
        percir = true;
    } else {
        iiid = std::max(idm1, idp1);
        idclow = idlow;
        idchgh = idhgh;
    }

    // On a sector of fewer directions than UE reaches below the sweep,
    // 2*MAX(IDM1,IDP1), MOD leaves ID at 0 or less, and gfortran reads
    // AC2(ID,IS,KCGRD(1)) as element ID+(IS-1)*MDC of the point's spectrum:
    // the previous frequency's last directions, or at the first frequency the
    // previous point's, inside AC2 as KCGRD(1) is at least 2.
    const float* const spectrum = ac2_ + (static_cast<fortran::Index>(kcgrd1 - 1) * mdc * msc);
    fortran::do_concurrent(1, msc, idlow - iiid, idhgh + iiid, [&](int is, int iddum) {
        const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
        const fortran::Index element = id + (static_cast<fortran::Index>(is - 1) * mdc);
        ue(is, iddum) = spectrum[element - 1] * spcsig(is) * jacobi;
    });

    // The tail beyond the highest frequency, each frequency from the one
    // below.
    for (int is = msc + 1; is <= ishgh; ++is) {
        fortran::do_concurrent(idlow - iiid, idhgh + iiid,
                               [&](int id) { ue(is, id) = ue(is - 1, id) * fachfr; });
    }

    fortran::do_concurrent(idclow, idchgh, isclw, ischg, [&](int id, int is) {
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
        const float sa1a = e00 * (ep1 * dal1 + em1 * dal2) * c3.pquad(2);
        const float sa1b = sa1a - ep1 * em1 * dal3 * c3.pquad(2);
        const float sa2a = e00 * (ep2 * dal1 + em2 * dal2) * c3.pquad(2);
        const float sa2b = sa2a - ep2 * em2 * dal3 * c3.pquad(2);
        sa1(is, id) = factor * sa1b;
        sa2(is, id) = factor * sa2b;

        if (itest >= 100 && testfl) {
            io.write(printf_, "(' E00 EP1 EM1 EP2 EM2  :',5E11.4)")
                << e00 << ep1 << em1 << ep2 << em2;
            io.write(printf_, "(' SA1A SA1B SA2A SA2B  :',4E11.4)") << sa1a << sa1b << sa2a << sa2b;
            io.write(printf_, "(' IS ID SA1() SA2()    :',2I4,2E12.4)")
                << is << id << sa1(is, id) << sa2(is, id);
            io.write(printf_, "(' FACTOR               : ',E12.4)") << factor;
        }

        da1c(is, id) = cons * af11(is) * (sa1a + sa1b);
        da1p(is, id) = factor * (dal1 * e00 - dal3 * em1) * c3.pquad(2);
        da1m(is, id) = factor * (dal2 * e00 - dal3 * ep1) * c3.pquad(2);
        da2c(is, id) = cons * af11(is) * (sa2a + sa2b);
        da2p(is, id) = factor * (dal1 * e00 - dal3 * em2) * c3.pquad(2);
        da2m(is, id) = factor * (dal2 * e00 - dal3 * ep2) * c3.pquad(2);
    });

    // The directions in turn, since with few directions an end copied may be
    // copied again.
    if (percir) {
        for (int id = 1; id <= idhgh - mdc; ++id) {
            const int id0 = 1 - id;
            fortran::do_concurrent(isclw, ischg, [&](int is) {
                sa1(is, mdc + id) = sa1(is, id);
                sa2(is, mdc + id) = sa2(is, id);
                da1c(is, mdc + id) = da1c(is, id);
                da1p(is, mdc + id) = da1p(is, id);
                da1m(is, mdc + id) = da1m(is, id);
                da2c(is, mdc + id) = da2c(is, id);
                da2p(is, mdc + id) = da2p(is, id);
                da2m(is, mdc + id) = da2m(is, id);
                sa1(is, id0) = sa1(is, mdc + id0);
                sa2(is, id0) = sa2(is, mdc + id0);
                da1c(is, id0) = da1c(is, mdc + id0);
                da1p(is, id0) = da1p(is, mdc + id0);
                da1m(is, id0) = da1m(is, mdc + id0);
                da2c(is, id0) = da2c(is, mdc + id0);
                da2p(is, id0) = da2p(is, mdc + id0);
                da2m(is, id0) = da2m(is, mdc + id0);
            });
        }
    }

    const float pi3 = fortran::powi<3>(2.F * c3.pi);
    fortran::do_concurrent(1, isstop, [&](int i) {
        const float sigpi = spcsig(i) * jacobi;
        for (int j = idcmin(i); j <= idcmax(i); ++j) {
            const int id = fortran::mod(j - 1 + mdc, mdc) + 1;
            sfnl(i, id) = -(2.F * (sa1(i, j) + sa2(i, j))) +
                          awg1 * (sa1(i - isp1, j - idp1) + sa2(i - isp1, j + idp1)) +
                          awg2 * (sa1(i - isp1, j - idp) + sa2(i - isp1, j + idp)) +
                          awg3 * (sa1(i - isp, j - idp1) + sa2(i - isp, j + idp1)) +
                          awg4 * (sa1(i - isp, j - idp) + sa2(i - isp, j + idp)) +
                          awg5 * (sa1(i - ism1, j + idm1) + sa2(i - ism1, j - idm1)) +
                          awg6 * (sa1(i - ism1, j + idm) + sa2(i - ism1, j - idm)) +
                          awg7 * (sa1(i - ism, j + idm1) + sa2(i - ism, j - idm1)) +
                          awg8 * (sa1(i - ism, j + idm) + sa2(i - ism, j - idm));
            dsnl(i, id) = -(2.F * (da1c(i, j) + da2c(i, j))) +
                          swg1 * (da1p(i - isp1, j - idp1) + da2p(i - isp1, j + idp1)) +
                          swg2 * (da1p(i - isp1, j - idp) + da2p(i - isp1, j + idp)) +
                          swg3 * (da1p(i - isp, j - idp1) + da2p(i - isp, j + idp1)) +
                          swg4 * (da1p(i - isp, j - idp) + da2p(i - isp, j + idp)) +
                          swg5 * (da1m(i - ism1, j + idm1) + da2m(i - ism1, j - idm1)) +
                          swg6 * (da1m(i - ism1, j + idm) + da2m(i - ism1, j - idm)) +
                          swg7 * (da1m(i - ism, j + idm1) + da2m(i - ism, j - idm1)) +
                          swg8 * (da1m(i - ism, j + idm) + da2m(i - ism, j - idm));
            if (testfl) {
                plnl4s(id, i, iptst) = sfnl(i, id) / sigpi;
                plnl4d(id, i, iptst) = dsnl(i, id) / pi3;
            }
            if constexpr (model::kRecordAdddis) {
                redc0(id, i, 1) = redc0(id, i, 1) + sfnl(i, id) / sigpi;
                redc1(id, i, 1) = redc1(id, i, 1) + dsnl(i, id) / pi3;
            }
            imatra(id, i) = imatra(id, i) + sfnl(i, id) / sigpi;
            imatda(id, i) = imatda(id, i) - dsnl(i, id) / pi3;
            if (itest >= 90 && testfl) {
                io.write(printf_, "(' IS ID SFNL DSNL SPCSIG:',2I4,3E12.4)")
                    << i << j << sfnl(i, id) << dsnl(i, id) << spcsig(i);
            }
        }
    });

    if (itest >= 50 && testfl) {
        io.write(printf_, "*");
        io.write(printf_, "*") << " SWSNL1 subroutine ";
        io.write(printf_, "(' IDP IDP1 IDM IDM1     :',4I5)") << idp << idp1 << idm << idm1;
        io.write(printf_, "(' ISP ISP1 ISM ISM1     :',4I5)") << isp << isp1 << ism << ism1;
        io.write(printf_, "(' ISLOW ISHGH IDLOW IDHG:',4I5)") << islow << ishgh << idlow << idhgh;
        io.write(printf_, "(' ICLW ICHG IDDLOW IDDTO:',2I5)") << isclw << ischg << iddlow << iddtop;
        io.write(printf_, "(' AWG1 AWG2 AWG3 AWG4   :',4E12.4)") << awg1 << awg2 << awg3 << awg4;
        io.write(printf_, "(' AWG5 AWG6 AWG7 AWG8   :',4E12.4)") << awg5 << awg6 << awg7 << awg8;
        io.write(printf_, "(' S4MI S4MA D4MI D4MA   :',4I6)")
            << c3.msc4mi << c3.msc4ma << c3.mdc4mi << c3.mdc4ma;
        io.write(printf_, "(' SNLC1  X  X2  CONS    :',4E12.4)") << snlc1 << x << x2 << cons;
        io.write(printf_, "(' DEPTH KMESPC FACHFR PI:',4E12.4)")
            << dep2(kcgrd1) << kmespc << fachfr << c3.pi;
        io.write(printf_, "(' JACOBI                :',E12.4)") << jacobi;
        io.write(printf_, "*");
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swsnl1(model::Sweep& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
                         const float* wwswg_, const int* idcmin_, const int* idcmax_, float* ue_,
                         float* sa1_, float* sa2_, float* da1c_, float* da1p_, float* da1m_,
                         float* da2c_, float* da2p_, float* da2m_, const float* spcsig_,
                         float snlc1, float kmespc, float fachfr, int isstop, float dal1,
                         float dal2, float dal3, float* sfnl_, float* dsnl_, const float* dep2_,
                         const float* ac2_, float* imatda_, float* imatra_, float* plnl4s_,
                         float* plnl4d_, int iddlow, int iddtop, float* redc0_, float* redc1_) {
    swsnl1_body(m, io, wwint_, wwawg_, wwswg_, idcmin_, idcmax_, ue_, sa1_, sa2_, da1c_, da1p_,
                da1m_, da2c_, da2p_, da2m_, spcsig_, snlc1, kmespc, fachfr, isstop, dal1, dal2,
                dal3, sfnl_, dsnl_, dep2_, ac2_, imatda_, imatra_, plnl4s_, plnl4d_, iddlow, iddtop,
                redc0_, redc1_);
}
#endif

void swsnl1(model::Modules& m, fortran::Io& io, const int* wwint_, const float* wwawg_,
            const float* wwswg_, const int* idcmin_, const int* idcmax_, float* ue_, float* sa1_,
            float* sa2_, float* da1c_, float* da1p_, float* da1m_, float* da2c_, float* da2p_,
            float* da2m_, const float* spcsig_, float snlc1, float kmespc, float fachfr, int isstop,
            float dal1, float dal2, float dal3, float* sfnl_, float* dsnl_, const float* dep2_,
            const float* ac2_, float* imatda_, float* imatra_, float* plnl4s_, float* plnl4d_,
            int iddlow, int iddtop, float* redc0_, float* redc1_) {
    swsnl1_body(m, io, wwint_, wwawg_, wwswg_, idcmin_, idcmax_, ue_, sa1_, sa2_, da1c_, da1p_,
                da1m_, da2c_, da2p_, da2m_, spcsig_, snlc1, kmespc, fachfr, isstop, dal1, dal2,
                dal3, sfnl_, dsnl_, dep2_, ac2_, imatda_, imatra_, plnl4s_, plnl4d_, iddlow, iddtop,
                redc0_, redc1_);
}

}  // namespace barracuda::swan
