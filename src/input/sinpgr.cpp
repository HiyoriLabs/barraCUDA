// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "input/sinpgr.hpp"

#include "command/ignore.hpp"
#include "command/inctim.hpp"
#include "command/inintg.hpp"
#include "command/initvd.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/readxy.hpp"

namespace barracuda::swan {

void sinpgr(model::Modules& m, fortran::Io& io, int igrid1, int igrid2, std::string_view snameg) {
    static int ient = 0;
    strace(m, io, ient, "SINPGR");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm1& c1 = m.swcomm1;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;

    inkeyw(m, io, "STA", "REG");
    if (keywis(m, io, "CURV")) {
        if (c3.oned) {
            msgerr(m, io, 4, "Impossible option: 1D-simulation with curvilinear grid");
            return;
        }
        if (c2.optg == 5) {
            msgerr(m, io, 4, "Curvilinear input grid cannot be used with unstructured grid");
            return;
        }
        c2.igtype(igrid1) = 2;
        float stagrx = 0.F;
        float stagry = 0.F;
        inreal(m, io, "STAGRX", stagrx, "STA", 0.F);
        inreal(m, io, "STAGRY", stagry, "STA", 0.F);
        c2.stagx(igrid1) = stagrx;
        c2.stagy(igrid1) = stagry;
        c2.mxg(igrid1) = c2.mxg(igrid1) - 1;
        c2.myg(igrid1) = c2.myg(igrid1) - 1;
        inintg(m, io, "MXINP", c2.mxg(igrid1), "STA", c3.mxc - 1);
        c2.mxg(igrid1) = c2.mxg(igrid1) + 1;
        // SWAN's branch for ONED here is left out: ONED returned above.
        inintg(m, io, "MYINP", c2.myg(igrid1), "STA", c3.myc - 1);
        c2.myg(igrid1) = c2.myg(igrid1) + 1;
    } else if (keywis(m, io, "UNSTRUC")) {
        if (c3.oned) {
            msgerr(m, io, 4, "1D-simulation cannot be done with unstructured grid");
            return;
        }
        if (c2.optg == 3) {
            msgerr(m, io, 4, "Unstructured input grid cannot be used with curvilinear grid");
            return;
        }
        c2.igtype(igrid1) = 3;
        c2.mxg(igrid1) = m.swangriddata.nvertsg;
        c2.myg(igrid1) = 1;
        if (igrid2 > 0) {
            c2.igtype(igrid2) = 3;
            c2.mxg(igrid2) = m.swangriddata.nvertsg;
            c2.myg(igrid2) = 1;
        }
    } else {
        ignore(m, io, "REG");
        c2.igtype(igrid1) = 1;
        if (m.swcomm4.kspher == 0) {
            readxy(m, io, "XPINP", "YPINP", c2.xpg(igrid1), c2.ypg(igrid1), "UNC", 0.F, 0.F);
            inreal(m, io, "ALPINP", c2.alpg(igrid1), "UNC", 0.F);
        } else {
            readxy(m, io, "XPINP", "YPINP", c2.xpg(igrid1), c2.ypg(igrid1), "REQ", 0.F, 0.F);
            inreal(m, io, "ALPINP", c2.alpg(igrid1), "STA", 0.F);
        }
        const float altmp = c2.alpg(igrid1) / 360.F;
        c2.alpg(igrid1) = c3.pi2 * (altmp - static_cast<float>(fortran::nint(altmp)));
        c2.cospg(igrid1) = math::cos(c2.alpg(igrid1));
        c2.sinpg(igrid1) = math::sin(c2.alpg(igrid1));
        c2.mxg(igrid1) = c2.mxg(igrid1) - 1;
        c2.myg(igrid1) = c2.myg(igrid1) - 1;
        inintg(m, io, "MXINP", c2.mxg(igrid1), "RQI", -1);
        if (c3.oned) {
            inintg(m, io, "MYINP", c2.myg(igrid1), "STA", 0);
            if (c2.myg(igrid1) != 0) {
                msgerr(m, io, 1, "1D-simulation: [myinp] set to zero !");
                c2.myg(igrid1) = 0;
            }
        } else {
            inintg(m, io, "MYINP", c2.myg(igrid1), "RQI", -1);
        }
        c2.mxg(igrid1) = c2.mxg(igrid1) + 1;
        c2.myg(igrid1) = c2.myg(igrid1) + 1;
        inreal(m, io, "DXINP", c2.dxg(igrid1), "RQI", 0.F);
        inreal(m, io, "DYINP", c2.dyg(igrid1), "STA", c2.dxg(igrid1));
    }

    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "EXC")) {
        inreal(m, io, "EXCVAL", c2.excfld(igrid1), "REQ", 0.F);
        if (igrid2 > 0) {
            c2.excfld(igrid2) = c2.excfld(igrid1);
        }
    }
    c2.leds(igrid1) = 1;
    if (igrid2 > 0) {
        c2.leds(igrid2) = 1;
    }

    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "NONSTAT")) {
        if (c3.nstatm == 0) {
            msgerr(m, io, 3, "keyword NONSTAT not allowed in stationary mode");
        }
        c3.nstatm = 1;
        if (igrid1 == 1 || igrid1 == 8) {
            msgerr(m, io, 2, "nonstationary input field not allowed in this case");
        }
        inctim(m, io, c4.itmopt, "TBEGINP", c2.iflbeg(igrid1), "REQ", 0.);
        initvd(m, io, "DELTINP", c2.iflint(igrid1), "REQ", 0.);
        inctim(m, io, c4.itmopt, "TENDINP", c2.iflend(igrid1), "STA", 1.E20);
        c2.ifldyn(igrid1) = 1;
        c2.ifltim(igrid1) = c2.iflbeg(igrid1);
        if (igrid2 > 0) {
            c2.iflbeg(igrid2) = c2.iflbeg(igrid1);
            c2.iflint(igrid2) = c2.iflint(igrid1);
            c2.iflend(igrid2) = c2.iflend(igrid1);
            c2.ifldyn(igrid2) = c2.ifldyn(igrid1);
            c2.ifltim(igrid2) = c2.ifltim(igrid1);
        }
        // The constants are REAL, so the comparisons take them in double
        // precision as single precision rounds them.
        if (c2.iflend(igrid1) < static_cast<double>(0.9E20F)) {
            const double rest =
                fortran::mod(c2.iflend(igrid1) - c2.iflbeg(igrid1), c2.iflint(igrid1));
            if (rest > static_cast<double>(0.01F) * c2.iflint(igrid1) &&
                rest < static_cast<double>(0.99F) * c2.iflint(igrid1)) {
                msgerr(m, io, 1, "[deltinp] is not a fraction of the period");
            }
        }
    }

    if (c2.mxg(igrid1) == 0 || c2.myg(igrid1) == 0) {
        return;
    }
    if (c2.igtype(igrid1) == 3) {
        return;
    }
    // MIP stays undefined in SWAN, and so do the pointers XQ and YQ; the
    // port leaves them zero and unallocated.
    model::Opsdat opstmp;
    opstmp.psname = snameg;
    opstmp.xp.allocate({0});
    opstmp.yp.allocate({0});
    if (c2.igtype(igrid1) == 1) {
        opstmp.pstype = "F";
        c1.xqlen = static_cast<float>(c2.mxg(igrid1) - 1) * c2.dxg(igrid1);
        opstmp.opr(3) = c1.xqlen;
        if (c3.oned) {
            c1.yqlen = c1.xqlen;
        } else {
            c1.yqlen = static_cast<float>(c2.myg(igrid1) - 1) * c2.dyg(igrid1);
        }
        opstmp.opr(4) = c1.yqlen;
        opstmp.opr(1) = c2.xpg(igrid1);
        opstmp.opr(2) = c2.ypg(igrid1);
        opstmp.opr(5) = c2.alpg(igrid1);
        opstmp.opi(1) = c2.mxg(igrid1);
        opstmp.opi(2) = c2.myg(igrid1);
    } else {
        opstmp.pstype = "H";
        opstmp.opr(1) = static_cast<float>(c2.mxg(igrid1) - 1);
        opstmp.opr(2) = static_cast<float>(c2.myg(igrid1) - 1);
        opstmp.opr(3) = 0.F;
        opstmp.opr(4) = 0.F;
        opstmp.opr(5) = 0.F;
        opstmp.opi(1) = c2.mxg(igrid1);
        opstmp.opi(2) = c2.myg(igrid1);
        if (c3.mcgrd > 1) {
            c1.xqlen = c3.xcgmax - c3.xcgmin;
            c1.yqlen = c3.ycgmax - c3.ycgmin;
        }
    }
    if (c4.itest >= 50 || m.swcomm4.intes >= 5) {
        if (opstmp.pstype == "F") {
            io.write(c4.printf,
                     "(' INP GRID PARAMETERS: ',/,"
                     "'IGRID , FRAMTYPE,XLENFR ,YLENFR  XPFR  YPFR    ALPFR',"
                     "'    MXFR MYFR',/,I2,1X,A,4X,"
                     "2(1X,E8.3), 2(1X,E10.3), F7.3, 2(1X,I4))")
                << igrid1 << "F" << c1.xqlen << c1.yqlen << c2.xpg(igrid1) << c2.ypg(igrid1)
                << c2.alpg(igrid1) << c2.mxg(igrid1) << c2.myg(igrid1);
        } else {
            io.write(c4.printf,
                     "(' INP GRID PARAMETERS: ',/,"
                     "'IGRID, FRAMTYPE ,XMAXFR ,YMAXFR XMINFR YMINFR  ALPFR',"
                     "'    MXFR MYFR',/,"
                     "I3,8X,A,1X,4(3X,I4),5X,E8.3,2(1X,I4))")
                << igrid1 << opstmp.pstype << c2.mxg(igrid1) - 1 << c2.myg(igrid1) - 1 << 0 << 0
                << 0.F << c2.mxg(igrid1) << c2.myg(igrid1);
        }
    }
    model::OutpData& od = m.outp_data;
    if (!od.lops) {
        od.fops.assign(1, opstmp);
        od.lops = true;
    } else {
        od.fops.push_back(opstmp);
    }

    if (igrid2 > 0) {
        c2.xpg(igrid2) = c2.xpg(igrid1);
        c2.ypg(igrid2) = c2.ypg(igrid1);
        c2.alpg(igrid2) = c2.alpg(igrid1);
        c2.cospg(igrid2) = c2.cospg(igrid1);
        c2.sinpg(igrid2) = c2.sinpg(igrid1);
        c2.dxg(igrid2) = c2.dxg(igrid1);
        c2.dyg(igrid2) = c2.dyg(igrid1);
        c2.mxg(igrid2) = c2.mxg(igrid1);
        c2.myg(igrid2) = c2.myg(igrid1);
        c2.stagx(igrid2) = c2.stagx(igrid1);
        c2.stagy(igrid2) = c2.stagy(igrid1);
        c2.igtype(igrid2) = c2.igtype(igrid1);
    }
}

}  // namespace barracuda::swan
