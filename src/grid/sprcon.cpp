// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "grid/sprcon.hpp"

#include <cmath>
#include <string>
#include <string_view>

#include "command/ocpmix.hpp"
#include "grid/sinbtg.hpp"
#include "grid/sinupt.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void sprcon(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, const int* kgrbnd_) {
    static int ient = 0;
    strace(m, io, ient, "SPRCON");
    model::Swcomm1& c1 = m.swcomm1;
    const model::Swcomm2& c2 = m.swcomm2;
    const model::Swcomm3& c3 = m.swcomm3;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;
    const int printf = m.ocpcomm4.printf;
    const int optg = c2.optg;
    constexpr std::string_view coordinates = "(' Coordinates :',2F10.2)";

    if (itest >= 10) {
        io.write(prtest, "(A)") << "Check location of computational grid";
    }
    if (optg == 1) {
        if (c3.oned) {
            if (std::abs(c2.alpg(1) - c3.alpc) > 0.0017F) {
                msgerr(m, io, 2,
                       " Difference between angle of bottom grid (alpinp) and computational grid "
                       "(alpc)");
                msgerr(m, io, 2, " greater than 0.1 degrees.");
            }
            for (int i = 0; i <= 1; ++i) {
                const float xr = static_cast<float>(i) * c3.xclen;
                const float xp = c3.xpc + (xr * c3.cospc);
                const float yp = c3.ypc + (xr * c3.sinpc);
                if (!sinbtg(m, io, xp, yp)) {
                    msgerr(m, io, 1, "Corner of comp grid outside bottom grid");
                    io.write(printf, coordinates) << (xp + c2.xoffs) << (yp + c2.yoffs);
                }
            }
        } else {
            for (int i = 0; i <= 1; ++i) {
                for (int j = 0; j <= 1; ++j) {
                    const float xr = static_cast<float>(i) * c3.xclen;
                    const float yr = static_cast<float>(j) * c3.yclen;
                    const float xp = (c3.xpc + (xr * c3.cospc)) - (yr * c3.sinpc);
                    const float yp = (c3.ypc + (xr * c3.sinpc)) + (yr * c3.cospc);
                    if (!sinbtg(m, io, xp, yp)) {
                        msgerr(m, io, 1, "Corner of comp grid outside bottom grid");
                        io.write(printf, coordinates) << (xp + c2.xoffs) << (yp + c2.yoffs);
                    }
                }
            }
        }
        const float xr = 0.5F * c3.xclen;
        const float yr = 0.5F * c3.yclen;
        const float xp = (c3.xpc + (xr * c3.cospc)) - (yr * c3.sinpc);
        const float yp = (c3.ypc + (xr * c3.sinpc)) + (yr * c3.cospc);
        if (!sinbtg(m, io, xp, yp)) {
            msgerr(m, io, 2, " Centre of comp. grid outside bottom grid");
        }
    } else if (optg == 5) {
        const model::SwanGriddata& gd = m.swangriddata;
        for (int i = 1; i <= gd.nverts; ++i) {
            if (gd.vmark(i) != 0) {
                const float xp = gd.xcugrd(i);
                const float yp = gd.ycugrd(i);
                if (!sinbtg(m, io, xp, yp)) {
                    msgerr(m, io, 1, "Corner of comp grid outside bottom grid");
                    io.write(printf, coordinates) << (xp + c2.xoffs) << (yp + c2.yoffs);
                }
            }
        }
    }

    const model::OutpData& o = m.outp_data;
    if (!o.lops) {
        return;
    }
    const auto check = [&](float xp, float yp) {
        sinupt(m, io, c1.sname.view(), xp, yp, xcgrid_, ycgrid_, kgrpnt_, kgrbnd_);
    };
    for (const model::Opsdat& cuops : o.fops) {
        c1.sname = cuops.psname;
        if (itest >= 80) {
            io.write(prtest, "(' test SPRCON ', A8)") << c1.sname;
        }
        if (c1.sname == "BOTTGRID" || c1.sname == "COMPGRID" || c1.sname == "WXGRID" ||
            c1.sname == "WYGRID" || c1.sname == "VXGRID" || c1.sname == "VYGRID" ||
            c1.sname == "WLEVGRID" || c1.sname == "FRICGRID") {
            continue;
        }
        if (itest >= 10) {
            io.write(prtest, "(A)")
                << ("Check location of output pointset " + std::string(c1.sname.trimmed()));
        }
        const fortran::Character<1> stype = cuops.pstype;
        if (stype == "F" && optg == 1) {
            c1.xqlen = cuops.opr(3);
            c1.yqlen = cuops.opr(4);
            c1.xpq = cuops.opr(1);
            c1.ypq = cuops.opr(2);
            c1.alpq = cuops.opr(5);
            c1.cospq = math::cos(c1.alpq);
            c1.sinpq = math::sin(c1.alpq);
            if (c3.oned) {
                for (int i = 0; i <= 1; ++i) {
                    const float xq = static_cast<float>(i) * c1.xqlen;
                    const float xp = c1.xpq + (xq * c1.cospq);
                    const float yp = c1.ypq + (xq * c1.sinpq);
                    check(xp, yp);
                }
            } else {
                for (int i = 0; i <= 1; ++i) {
                    for (int j = 0; j <= 1; ++j) {
                        const float xq = static_cast<float>(i) * c1.xqlen;
                        const float yq = static_cast<float>(j) * c1.yqlen;
                        const float xp = (c1.xpq + (xq * c1.cospq)) - (yq * c1.sinpq);
                        const float yp = (c1.ypq + (xq * c1.sinpq)) + (yq * c1.cospq);
                        check(xp, yp);
                    }
                }
            }
        }
        if (stype == "C") {
            const int mxk = cuops.mip;
            if (mxk != 0) {
                check(cuops.xp(1), cuops.yp(1));
                check(cuops.xp(mxk), cuops.yp(mxk));
            }
        }
        if (stype == "P" || stype == "U") {
            const int mip = cuops.mip;
            for (int ip = 1; ip <= mip; ++ip) {
                check(cuops.xp(ip), cuops.yp(ip));
            }
        }
        if (stype == "R") {
            const int mip = cuops.mip;
            // DO IP = 1, MIP, MIP: IP = 1 only.
            for (int ip = 1; ip <= mip; ip += mip) {
                check(cuops.xp(ip), cuops.yp(ip));
                check(cuops.xq(ip), cuops.yq(ip));
            }
        }
        if (stype == "N") {
            const int mip = cuops.mip;
            c1.xqlen = cuops.opr(1);
            if (c1.xqlen != -999.F) {
                c1.yqlen = cuops.opr(2);
                c1.xpq = cuops.opr(3);
                c1.ypq = cuops.opr(4);
                c1.alpq = cuops.opr(5);
                c1.cospq = math::cos(c1.alpq);
                c1.sinpq = math::sin(c1.alpq);
                for (int i = 0; i <= 1; ++i) {
                    for (int j = 0; j <= 1; ++j) {
                        const float xq = static_cast<float>(i) * c1.xqlen;
                        const float yq = static_cast<float>(j) * c1.yqlen;
                        const float xp = (c1.xpq + (xq * c1.cospq)) - (yq * c1.sinpq);
                        const float yp = (c1.ypq + (xq * c1.sinpq)) + (yq * c1.cospq);
                        check(xp, yp);
                    }
                }
            } else {
                for (int ip = 1; ip <= mip; ++ip) {
                    check(cuops.xp(ip), cuops.yp(ip));
                }
            }
        }
    }
}

}  // namespace barracuda::swan
