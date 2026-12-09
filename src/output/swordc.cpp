// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swordc.hpp"

#include <algorithm>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void swordc(model::Modules& m, fortran::Io& io, const int* outi_, double* outr_, const int* ivtyp_,
            std::string_view rtype, std::string_view psname, int& nvoqp, bool* oqproc_, int& bkc,
            int* voqr_, double& ourqt, bool& logact) {
    static int ient = 0;
    strace(m, io, ient, "SWORDC");
    constexpr int nmovar = model::Swcomm1::nmovar;
    const fortran::ArrayView<const int, 1> outi(outi_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<double, 1> outr(outr_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const int, 1> ivtyp(ivtyp_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<bool, 1> oqproc(oqproc_, {nmovar});
    const fortran::ArrayView<int, 1> voqr(voqr_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const auto& t = m.timecomm;
    const int icur = m.swcomm3.icur;

    if (m.swcomm3.nstatm == 1) {
        const double dif = t.tfinc - t.timco;
        double tnext = 0.;
        if (outr(1) < t.tinic) {
            tnext = t.tinic;
        } else {
            tnext = outr(1);
        }
        if (m.m_parall.parll && ourqt == -9999.) {
            ourqt = outr(1);
        }
        if (m.ocpcomm4.itest >= 60) {
            io.write(m.ocpcomm4.prtest, "*")
                << " output times " << tnext << outr(2) << t.dt << t.tfinc << t.timco;
        }
        if (std::abs(dif) < 0.5 * t.dt && outr(2) < 0.) {
            outr(1) = t.timco;
            logact = true;
        } else if (outr(2) > 0. && t.timco >= tnext) {
            outr(1) = tnext + outr(2);
            logact = true;
        } else {
            logact = false;
            return;
        }
        if (logact) {
            m.outp_data.ntvtk(outi(2)) = m.outp_data.ntvtk(outi(2)) + 1;
        }
    } else {
        logact = true;
    }
    oqproc(1) = true;
    voqr(1) = 1;
    oqproc(2) = true;
    voqr(2) = 2;
    for (int ivt = 3; ivt <= nmovar; ++ivt) {
        voqr(ivt) = 0;
        oqproc(ivt) = false;
    }
    oqproc(24) = true;
    voqr(24) = 3;
    oqproc(25) = true;
    voqr(25) = 4;
    nvoqp = 4;
    const int nvar = outi(3);
    for (int ivar = 1; ivar <= nvar; ++ivar) {
        const int ivtype = ivtyp(ivar);
        if (ivtype < 1 || ivtype > nmovar) {
            msgerr(m, io, 2, "wrong value for IVTYPE");
            io.write(m.ocpcomm4.printf, "(' type, points, var: ', A4, 2X, A8, 2X, 2I8)")
                << rtype << psname << ivtype << nvar;
            continue;
        }
        if (m.swcomm1.ovsvty(ivtype) <= 2 && !oqproc(ivtype)) {
            nvoqp = nvoqp + 1;
            voqr(ivtype) = nvoqp;
        } else if (m.swcomm1.ovsvty(ivtype) == 3 && !oqproc(ivtype)) {
            nvoqp = nvoqp + 2;
            voqr(ivtype) = nvoqp - 1;
        }
        oqproc(ivtype) = true;
        if (m.ocpcomm4.itest >= 80 || m.swcomm4.ioutes >= 20) {
            io.write(m.ocpcomm4.prtest, "(' SWORDC, output quantity:', 3I6)")
                << ivar << ivtype << voqr(ivtype);
        }
        if (ivtype == 33) {
            if (!oqproc(32)) {
                nvoqp = nvoqp + 1;
                voqr(32) = nvoqp;
                oqproc(32) = true;
            }
        }
        if (ivtype == 59) {
            if (!oqproc(18)) {
                nvoqp = nvoqp + 1;
                voqr(18) = nvoqp;
                oqproc(18) = true;
            }
            if (!oqproc(58)) {
                nvoqp = nvoqp + 1;
                voqr(58) = nvoqp;
                oqproc(58) = true;
            }
        }
        if ((ivtype == 100) || (ivtype == 110) || (ivtype == 120) || (ivtype == 130) ||
            (ivtype == 140) || (ivtype == 150) || (ivtype == 160)) {
            if (!oqproc(4)) {
                nvoqp = nvoqp + 1;
                voqr(4) = nvoqp;
                oqproc(4) = true;
            }
            if (!oqproc(26)) {
                // Two columns: the wind is a vector.
                nvoqp = nvoqp + 2;
                voqr(26) = nvoqp - 1;
                oqproc(26) = true;
            }
        }
        if (ivtype == 10 || ivtype == 11 || ivtype == 12 || ivtype == 13 || ivtype == 14 ||
            ivtype == 16 || ivtype == 21 || ivtype == 22 || ivtype == 43 || ivtype == 44 ||
            ivtype == 48 || ivtype == 53 || ivtype == 58) {
            bkc = std::max(1, bkc);
        }
        if (ivtype == 15 || ivtype == 17 || ivtype == 18 || ivtype == 19 || ivtype == 20 ||
            ivtype == 28 || ivtype == 32 || ivtype == 33 || ivtype == 42 || ivtype == 47 ||
            ivtype == 59 || ivtype == 71) {
            bkc = 2;
        }
        if (ivtype == 11 && icur > 0) {
            bkc = 2;
        }
        if (bkc > 0) {
            if (!oqproc(4)) {
                nvoqp = nvoqp + 1;
                voqr(4) = nvoqp;
                oqproc(4) = true;
            }
            if (!oqproc(5) && icur > 0) {
                nvoqp = nvoqp + 2;
                voqr(5) = nvoqp - 1;
                oqproc(5) = true;
            }
        }
        if (ivtype == 100 || ivtype == 110 || ivtype == 120 || ivtype == 130 || ivtype == 140 ||
            ivtype == 150 || ivtype == 160) {
            bkc = 2;
        }
    }
    if (rtype.substr(0, 2) == "SP" || rtype.substr(0, 2) == "NE") {
        oqproc(4) = true;
        voqr(4) = nvoqp + 1;
        nvoqp = nvoqp + 1;
        bkc = 1;
        if (icur > 0) {
            bkc = 2;
            oqproc(5) = true;
            voqr(5) = nvoqp + 1;
            nvoqp = nvoqp + 2;
        }
    }
#ifdef BARRACUDA_NETCDF
    // Any NetCDF file gets the significant wave height and the wind.
    auto& filenm = m.ocpcomm2.filenm;
    filenm = m.outp_data.outp_files(outi(2));
    if (fortran::index(filenm.view(), ".NC") != 0 || fortran::index(filenm.view(), ".nc") != 0) {
        if (!oqproc(10)) {
            nvoqp = nvoqp + 1;
            voqr(10) = nvoqp;
            oqproc(10) = true;
        }
        if (!oqproc(26)) {
            nvoqp = nvoqp + 2;
            voqr(26) = nvoqp - 1;
            oqproc(26) = true;
        }
    }
#endif
}

}  // namespace barracuda::swan
