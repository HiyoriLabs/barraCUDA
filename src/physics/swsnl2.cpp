// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/swsnl2.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swsnl2(model::Sweep& m, fortran::Io& io, int iddlow, int iddtop,
                         const int* wwint_, const float* wwawg_, float* ue_, float* sa1_,
                         int isstop, float* sa2_, const float* spcsig_, float snlc1, float dal1,
                         float dal2, float dal3, float* sfnl_, const float* dep2_,
                         const float* ac2_, float kmespc, float* redc0_, float* redc1_,
                         float* imatda_, float* imatra_, float fachfr, float* plnl4s_,
                         const int* idcmin_, const int* idcmax_) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    constexpr int mreds = model::Swcomm3::mreds;
    const fortran::Bounds frequencies(c.msc4mi, c.msc4ma);
    const fortran::Bounds directions(c.mdc4mi, c.mdc4ma);
    const fortran::ArrayView<const int, 1> wwint(wwint_, {24});
    const fortran::ArrayView<const float, 1> wwawg(wwawg_, {8});
    const fortran::ArrayView<float, 2> ue(ue_, {frequencies, directions});
    const fortran::ArrayView<float, 2> sa1(sa1_, {frequencies, directions});
    const fortran::ArrayView<float, 2> sa2(sa2_, {frequencies, directions});
    const fortran::ArrayView<float, 2> sfnl(sfnl_, {frequencies, directions});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c.mcgrd});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> plnl4s(plnl4s_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const auto& af11 = m.m_snl4.af11;
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int out = m.ocpcomm4.printf;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSNL2");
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

    fortran::do_concurrent(c.msc4mi, c.msc4ma, c.mdc4mi, c.mdc4ma, [&](int is, int id) {
        ue(is, id) = 0.F;
        sa1(is, id) = 0.F;
        sa2(is, id) = 0.F;
        sfnl(is, id) = 0.F;
    });

    // The shallow-water scaling of the interactions.
    const float snlcs1 = c.pquad(3);
    const float snlcs2 = c.pquad(4);
    const float snlcs3 = c.pquad(5);
    // swancom4.f:1410: maxss, 0.5 the source; 1411: maxss, -1.E15 the source.
    const float x = fortran::maxss((0.75F * dep2(k1)) * kmespc, 0.5F);
    const float x2 = fortran::maxss(snlcs3 * x, -1.E15F);
    const float cons = snlc1 * (1.F + ((snlcs1 / x) * (1.F - snlcs2 * x)) * math::exp(x2));

    // From action density to energy density over the radian frequency.
    const float jacobi = 2.F * c.pi;

    // A sweep over the full circle is computed over the circle and its ends
    // copied around; otherwise over the sweep and the bins it reaches.
    bool percir = false;
    int idclow = 0;
    int idchgh = 0;
    int iiid = 0;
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
    const float* const spectrum = ac2_ + (static_cast<fortran::Index>(k1 - 1) * mdc * msc);
    fortran::do_concurrent(1, msc, idlow - iiid, idhgh + iiid, [&](int is, int iddum) {
        const int id = (iddum - 1 + mdc) % mdc + 1;
        const fortran::Index element = id + (static_cast<fortran::Index>(is - 1) * mdc);
        ue(is, iddum) = (spectrum[element - 1] * spcsig(is)) * jacobi;
    });

    // The tail beyond the highest frequency, each frequency from the one
    // below.
    for (int is = msc + 1; is <= ishgh; ++is) {
        fortran::do_concurrent(idlow - iiid, idhgh + iiid,
                               [&](int id) { ue(is, id) = ue(is - 1, id) * fachfr; });
    }

    // The interactions of each bin with its two quadruplets, mirrored.
    fortran::do_concurrent(idclow, idchgh, isclw, ischg, [&](int id, int is) {
        const float e00 = ue(is, id);
        const float ep1 = ((awg1 * ue(is + isp1, id + idp1) + awg2 * ue(is + isp1, id + idp)) +
                           awg3 * ue(is + isp, id + idp1)) +
                          awg4 * ue(is + isp, id + idp);
        const float em1 = ((awg5 * ue(is + ism1, id - idm1) + awg6 * ue(is + ism1, id - idm)) +
                           awg7 * ue(is + ism, id - idm1)) +
                          awg8 * ue(is + ism, id - idm);
        const float ep2 = ((awg1 * ue(is + isp1, id - idp1) + awg2 * ue(is + isp1, id - idp)) +
                           awg3 * ue(is + isp, id - idp1)) +
                          awg4 * ue(is + isp, id - idp);
        const float em2 = ((awg5 * ue(is + ism1, id + idm1) + awg6 * ue(is + ism1, id + idm)) +
                           awg7 * ue(is + ism, id + idm1)) +
                          awg8 * ue(is + ism, id + idm);
        const float factor = (cons * af11(is)) * e00;
        const float sa1a = (e00 * (ep1 * dal1 + em1 * dal2)) * c.pquad(2);
        const float sa1b = sa1a - ((ep1 * em1) * dal3) * c.pquad(2);
        const float sa2a = (e00 * (ep2 * dal1 + em2 * dal2)) * c.pquad(2);
        const float sa2b = sa2a - ((ep2 * em2) * dal3) * c.pquad(2);
        sa1(is, id) = factor * sa1b;
        sa2(is, id) = factor * sa2b;

        if (m.ocpcomm4.itest >= 100 && testfl) {
            io.write(out, "(' E00 EP1 EM1 EP2 EM2  :',5E11.4)") << e00 << ep1 << em1 << ep2 << em2;
            io.write(out, "(' SA1A SA1B SA2A SA2B  :',4E11.4)") << sa1a << sa1b << sa2a << sa2b;
            io.write(out, "(' IS ID SA1() SA2()    :',2I4,2E12.4)")
                << is << id << sa1(is, id) << sa2(is, id);
            io.write(out, "(' FACTOR ISLOW         : ',E12.4,I4)") << factor << islow;
        }
    });

    // The directions in turn, since on a sector narrower than the
    // quadruplets an end copied may be copied again.
    if (percir) {
        for (int id = 1; id <= idhgh - mdc; ++id) {
            const int id0 = 1 - id;
            fortran::do_concurrent(isclw, ischg, [&](int is) {
                sa1(is, mdc + id) = sa1(is, id);
                sa2(is, mdc + id) = sa2(is, id);
                sa1(is, id0) = sa1(is, mdc + id0);
                sa2(is, id0) = sa2(is, mdc + id0);
            });
        }
    }

    // The source term of each bin in the sweep, explicit where it adds
    // action and otherwise in the diagonal.
    const int iptst = m.swcomm4.iptst;
    fortran::do_concurrent(1, isstop, [&](int i) {
        const float sigpi = spcsig(i) * jacobi;
        for (int j = idcmin(i); j <= idcmax(i); ++j) {
            const int id = (j - 1 + mdc) % mdc + 1;
            float sum = -(2.F * (sa1(i, j) + sa2(i, j)));
            sum = sum + awg1 * (sa1(i - isp1, j - idp1) + sa2(i - isp1, j + idp1));
            sum = sum + awg2 * (sa1(i - isp1, j - idp) + sa2(i - isp1, j + idp));
            sum = sum + awg3 * (sa1(i - isp, j - idp1) + sa2(i - isp, j + idp1));
            sum = sum + awg4 * (sa1(i - isp, j - idp) + sa2(i - isp, j + idp));
            sum = sum + awg5 * (sa1(i - ism1, j + idm1) + sa2(i - ism1, j - idm1));
            sum = sum + awg6 * (sa1(i - ism1, j + idm) + sa2(i - ism1, j - idm));
            sum = sum + awg7 * (sa1(i - ism, j + idm1) + sa2(i - ism, j - idm1));
            sum = sum + awg8 * (sa1(i - ism, j + idm) + sa2(i - ism, j - idm));
            sfnl(i, id) = sum;
            if (testfl) {
                plnl4s(id, i, iptst) = sfnl(i, id) / sigpi;
            }
            if (sfnl(i, id) > 0.F) {
                imatra(id, i) = imatra(id, i) + sfnl(i, id) / sigpi;
                if constexpr (model::kRecordAdddis) {
                    redc0(id, i, 1) = redc0(id, i, 1) + sfnl(i, id) / sigpi;
                }
            } else {
                // swancom4.f:1544, and 1546 with the same result: maxss, 1.E-18 the
                // source.
                imatda(id, i) =
                    imatda(id, i) - sfnl(i, id) / fortran::maxss(ac2(id, i, k1) * sigpi, 1.E-18F);
                if constexpr (model::kRecordAdddis) {
                    redc1(id, i, 1) = redc1(id, i, 1) +
                                      sfnl(i, id) / fortran::maxss(ac2(id, i, k1) * sigpi, 1.E-18F);
                }
            }
        }
    });

    if (m.ocpcomm4.itest >= 40 && testfl) {
        io.write(out, "*") << " SWSNL2 subroutine ";
        io.write(out, "(' IDP IDP1 IDM IDM1     :',4I5)") << idp << idp1 << idm << idm1;
        io.write(out, "(' ISP ISP1 ISM ISM1     :',4I5)") << isp << isp1 << ism << ism1;
        io.write(out, "(' ISHG IDDLOW IDDTOP    :',3I5)") << ishgh << iddlow << iddtop;
        io.write(out, "(' ICLW ICHG IDLOW IDHGH :',4I5)") << isclw << ischg << idlow << idhgh;
        io.write(out, "(' AWG1 AWG2 AWG3 AWG4   :',4E12.4)") << awg1 << awg2 << awg3 << awg4;
        io.write(out, "(' AWG5 AWG6 AWG7 AWG8   :',4E12.4)") << awg5 << awg6 << awg7 << awg8;
        io.write(out, "(' S4MI S4MA D4MI D4MA   :',4I6)")
            << c.msc4mi << c.msc4ma << c.mdc4mi << c.mdc4ma;
        io.write(out, "(' SNLC1  X  X2  CONS    :',4E12.4)") << snlc1 << x << x2 << cons;
        io.write(out, "(' DEPTH KMESPC FACHFR PI:',4E12.4)")
            << dep2(k1) << kmespc << fachfr << c.pi;
        io.write(out, "(' JACOBI  ISLOW         :',E12.4,I4)") << jacobi << islow;
        io.write(out, "*");
    }
}

}  // namespace barracuda::swan
