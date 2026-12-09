// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/fac4ww.hpp"

#include <algorithm>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void fac4ww(model::Modules& m, fortran::Io& io, float& xis, float& snlc1, float& dal1, float& dal2,
            float& dal3, const float* spcsig_, int* wwint_, float* wwawg_, float* wwswg_) {
    model::Swcomm3& c = m.swcomm3;
    const int msc = c.msc;
    const int mdc = c.mdc;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<int, 1> wwint(wwint_, {24});
    const fortran::ArrayView<float, 1> wwawg(wwawg_, {8});
    const fortran::ArrayView<float, 1> wwswg(wwswg_, {8});
    fortran::Array<float, 1>& af11 = m.m_snl4.af11;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "FAC4WW");
    }

    if (af11.allocated()) {
        af11.deallocate();
    }

    const int msc2 = static_cast<int>(static_cast<float>(msc) / 2.0F);
    const int msc1 = msc2 - 1;
    xis = spcsig(msc2) / spcsig(msc1);

    const float lambda = c.pquad(1);
    snlc1 = 1.F / fortran::powi<4>(c.grav);
    const float lamm2 = (1.F - lambda) * (1.F - lambda);
    const float lamp2 = (1.F + lambda) * (1.F + lambda);
    const float delth3 = math::acos(((lamm2 * lamm2 + 4.F) - lamp2 * lamp2) / (4.F * lamm2));
    const float aux1 = math::sin(delth3);
    const float delth4 = math::asin(-((aux1 * lamm2) / lamp2));
    dal1 = 1.F / fortran::powi<4>(1.F + lambda);
    dal2 = 1.F / fortran::powi<4>(1.F - lambda);
    dal3 = (2.F * dal1) * dal2;

    // Direction offsets and weights of the two interacting wavenumbers.
    const float cidp = std::abs(delth4 / c.ddir);
    const int idp = static_cast<int>(cidp);
    const int idp1 = idp + 1;
    const float widp = cidp - static_cast<float>(idp);
    const float widp1 = 1.F - widp;
    const float cidm = std::abs(delth3 / c.ddir);
    const int idm = static_cast<int>(cidm);
    const int idm1 = idm + 1;
    const float widm = cidm - static_cast<float>(idm);
    const float widm1 = 1.F - widm;

    // Frequency offsets and weights.
    const float xisln = math::log(xis);
    const int isp = static_cast<int>(math::log(1.F + lambda) / xisln);
    const int isp1 = isp + 1;
    const float wisp = ((1.F + lambda) - fortran::powi(xis, isp)) /
                       (fortran::powi(xis, isp1) - fortran::powi(xis, isp));
    const float wisp1 = 1.F - wisp;
    const int ism = static_cast<int>(math::log(1.F - lambda) / xisln);
    const int ism1 = ism - 1;
    const float wism = (fortran::powi(xis, ism) - (1.F - lambda)) /
                       (fortran::powi(xis, ism) - fortran::powi(xis, ism1));
    const float wism1 = 1.F - wism;

    const int islow = 1 + ism1;
    const int ishgh = msc + isp1 - ism1;
    const int isclw = 1;
    const int ischg = msc - ism1;
    const int idlow = 1 - mdc - std::max(idm1, idp1);
    const int idhgh = mdc + mdc + std::max(idm1, idp1);

    c.msc4mi = islow;
    c.msc4ma = ishgh;
    c.mdc4mi = idlow;
    c.mdc4ma = idhgh;
    const int mscmax = c.msc4ma - c.msc4mi + 1;
    const int mdcmax = c.mdc4ma - c.mdc4mi + 1;

    const float awg1 = widp * wisp;
    const float awg2 = widp1 * wisp;
    const float awg3 = widp * wisp1;
    const float awg4 = widp1 * wisp1;
    const float awg5 = widm * wism;
    const float awg6 = widm1 * wism;
    const float awg7 = widm * wism1;
    const float awg8 = widm1 * wism1;

    // The nearest of the four grid points of each wavenumber.
    int ispp = 0;
    int idpp = 0;
    if (awg1 < awg2) {
        if (awg2 < awg3) {
            if (awg3 < awg4) {
                ispp = isp;
                idpp = idp;
            } else {
                ispp = isp;
                idpp = idp1;
            }
        } else if (awg2 < awg4) {
            ispp = isp;
            idpp = idp;
        } else {
            ispp = isp1;
            idpp = idp;
        }
    } else if (awg1 < awg3) {
        if (awg3 < awg4) {
            ispp = isp;
            idpp = idp;
        } else {
            ispp = isp;
            idpp = idp1;
        }
    } else if (awg1 < awg4) {
        ispp = isp;
        idpp = idp;
    } else {
        ispp = isp1;
        idpp = idp1;
    }
    int ismm = 0;
    int idmm = 0;
    if (awg5 < awg6) {
        if (awg6 < awg7) {
            if (awg7 < awg8) {
                ismm = ism;
                idmm = idm;
            } else {
                ismm = ism;
                idmm = idm1;
            }
        } else if (awg6 < awg8) {
            ismm = ism;
            idmm = idm;
        } else {
            ismm = ism1;
            idmm = idm;
        }
    } else if (awg5 < awg7) {
        if (awg7 < awg8) {
            ismm = ism;
            idmm = idm;
        } else {
            ismm = ism;
            idmm = idm1;
        }
    } else if (awg5 < awg8) {
        ismm = ism;
        idmm = idm;
    } else {
        ismm = ism1;
        idmm = idm1;
    }

    wwint(1) = idp;
    wwint(2) = idp1;
    wwint(3) = idm;
    wwint(4) = idm1;
    wwint(5) = isp;
    wwint(6) = isp1;
    wwint(7) = ism;
    wwint(8) = ism1;
    wwint(9) = islow;
    wwint(10) = ishgh;
    wwint(11) = isclw;
    wwint(12) = ischg;
    wwint(13) = idlow;
    wwint(14) = idhgh;
    wwint(15) = c.msc4mi;
    wwint(16) = c.msc4ma;
    wwint(17) = c.mdc4mi;
    wwint(18) = c.mdc4ma;
    wwint(19) = mscmax;
    wwint(20) = mdcmax;
    wwint(21) = idpp;
    wwint(22) = idmm;
    wwint(23) = ispp;
    wwint(24) = ismm;

    wwawg(1) = awg1;
    wwawg(2) = awg2;
    wwawg(3) = awg3;
    wwawg(4) = awg4;
    wwawg(5) = awg5;
    wwawg(6) = awg6;
    wwawg(7) = awg7;
    wwawg(8) = awg8;

    wwswg(1) = awg1 * awg1;
    wwswg(2) = awg2 * awg2;
    wwswg(3) = awg3 * awg3;
    wwswg(4) = awg4 * awg4;
    wwswg(5) = awg5 * awg5;
    wwswg(6) = awg6 * awg6;
    wwswg(7) = awg7 * awg7;
    wwswg(8) = awg8 * awg8;

    // AF11 = f**11, continued geometrically beyond both ends of the grid.
    af11.allocate({fortran::Bounds(c.msc4mi, c.msc4ma)});
    for (int is = 1; is <= msc; ++is) {
        af11(is) = fortran::powi<11>(spcsig(is) / (2.F * c.pi));
    }
    float freq = spcsig(msc) / (2.F * c.pi);
    for (int is = msc + 1; is <= ishgh; ++is) {
        freq = freq * xis;
        af11(is) = fortran::powi<11>(freq);
    }
    freq = spcsig(1) / (2.F * c.pi);
    for (int is = 0; is >= islow; --is) {
        freq = freq / xis;
        af11(is) = fortran::powi<11>(freq);
    }

    if (islow < c.msc4mi || ishgh > c.msc4ma || idlow < c.mdc4mi || idhgh > c.mdc4ma) {
        io.write(m.ocpcomm4.printf,
                 "( ' ** Error : array bounds and maxima in subr FAC4WW, ',"
                 "           ' point ', 2I5,"
                 "         /,'            ISL,ISH : ',2I4, '   IDL,IDH : ',2I4,"
                 "         /,'            SMI,SMA : ',2I4, '   DMI,DMA : ',2I4)")
            << c.ixcgrd(1) << c.iycgrd(1) << islow << ishgh << idlow << idhgh << c.msc4mi
            << c.msc4ma << c.mdc4mi << c.mdc4ma;
    }

    if (m.ocpcomm4.itest >= 40) {
        const float rade = 360.0F / (2.F * c.pi);
        io.write(m.ocpcomm4.printf, "*");
        io.write(m.ocpcomm4.printf, "*") << " FAC4WW subroutine ";
        io.write(m.ocpcomm4.printf, "(' THET3 THET4 DDIR XIS  :',4E12.4)")
            << delth4 * rade << delth3 * rade << c.ddir * rade << xis;
        io.write(m.ocpcomm4.printf, "(' IDP IDP1 IDM IDM1     :',4I5)")
            << idp << idp1 << idm << idm1;
        io.write(m.ocpcomm4.printf, "(' WIDP WIDP1 WIDM WIDM1 :',4E12.4)")
            << widp << widp1 << widm << widm1;
        io.write(m.ocpcomm4.printf, "(' ISP ISP1 ISM ISM1     :',4I5)")
            << isp << isp1 << ism << ism1;
        io.write(m.ocpcomm4.printf, "(' WISP WISP1 WISM WISM1 :',4E12.4)")
            << wisp << wisp1 << wism << wism1;
        io.write(m.ocpcomm4.printf, "(' ICLW ICHG             :',2I5)") << isclw << ischg;
        io.write(m.ocpcomm4.printf, "(' AWG1 AWG2 AWG3 AWG4   :',4E12.4)")
            << awg1 << awg2 << awg3 << awg4;
        io.write(m.ocpcomm4.printf, "(' AWG5 AWG6 AWG7 AWG8   :',4E12.4)")
            << awg5 << awg6 << awg7 << awg8;
        io.write(m.ocpcomm4.printf, "(' S4MI S4MA D4MI D4MA   :',4I6)")
            << c.msc4mi << c.msc4ma << c.mdc4mi << c.mdc4ma;
        io.write(m.ocpcomm4.printf, "(' ISLOW ISHG IDLOW IDHG :',4I5)")
            << islow << ishgh << idlow << idhgh;
        io.write(m.ocpcomm4.printf, "*");
    }
}

}  // namespace barracuda::swan
