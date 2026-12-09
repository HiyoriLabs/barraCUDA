// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoexc.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/cvmesh.hpp"
#include "mathlib/math.hpp"
#include "output/evalf.hpp"

namespace barracuda::swan {

void swoexc(model::Modules& m, fortran::Io& io, char pstype, const int* opi_, const float* opr_,
            const float* x_, const float* y_, int mip, float* xp_, float* yp_, float* xc_,
            float* yc_, const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_,
            const bool* /*cross_*/) {
    static int ient = 0;
    strace(m, io, ient, "SWOEXC");
    auto& c1 = m.swcomm1;
    auto& c3 = m.ocpcomm3;
    auto& g = m.swcomm3;
    auto& par = m.m_parall;
    const fortran::ArrayView<const int, 1> opi(opi_, {2});
    const fortran::ArrayView<const float, 1> opr(opr_, {5});
    const fortran::ArrayView<const float, 1> x(x_, {mip});
    const fortran::ArrayView<const float, 1> y(y_, {mip});
    const fortran::ArrayView<float, 1> xp(xp_, {mip});
    const fortran::ArrayView<float, 1> yp(yp_, {mip});
    const fortran::ArrayView<float, 1> xc(xc_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<float, 1> yc(yc_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {g.mxc, g.myc});
    const auto fmt63 =
        "(' SWOEXC, PROBLEM  COORD:', 2(1X,F12.4),/,'         COMPUT   COORD:', 2(1X,F12.4))";

    if (pstype == 'F') {
        c3.mxq = opi(1);
        c3.myq = opi(2);
        c1.alpq = opr(5);
        c1.cospq = math::cos(c1.alpq);
        c1.sinpq = math::sin(c1.alpq);
        c1.xpq = opr(1);
        c1.ypq = opr(2);
        c1.xqlen = opr(3);
        c1.yqlen = opr(4);
        c1.xqp = -(c1.xpq * c1.cospq) - c1.ypq * c1.sinpq;
        c1.yqp = c1.xpq * c1.sinpq - c1.ypq * c1.cospq;
        if (c3.mxq > 1) {
            c3.dxq = c1.xqlen / static_cast<float>(c3.mxq - 1);
        } else {
            c3.dxq = 0.01F;
        }
        if (c3.myq > 1) {
            c3.dyq = c1.yqlen / static_cast<float>(c3.myq - 1);
        } else {
            c3.dyq = 0.01F;
        }
        int ip = 0;
        for (int iyq = 1; iyq <= c3.myq; ++iyq) {
            const float yy = static_cast<float>(iyq - 1) * c3.dyq;
            const float xp1 = c1.xpq - yy * c1.sinpq;
            const float yp1 = c1.ypq + yy * c1.cospq;
            for (int ixq = 1; ixq <= c3.mxq; ++ixq) {
                const float xx = static_cast<float>(ixq - 1) * c3.dxq;
                ip = ip + 1;
                xp(ip) = xp1 + xx * c1.cospq;
                yp(ip) = yp1 + xx * c1.sinpq;
            }
        }
    } else if (pstype == 'H') {
        const float xcmax = opr(1);
        const float ycmax = opr(2);
        const float xcmin = opr(3);
        const float ycmin = opr(4);
        c1.alpq = opr(5);
        c3.mxq = opi(1);
        c3.myq = opi(2);
        c1.cospq = math::cos(c1.alpq);
        c1.sinpq = math::sin(c1.alpq);
        float dcxq = 0.F;
        if (c3.mxq > 1) {
            dcxq = (xcmax - xcmin) / static_cast<float>(c3.mxq - 1);
        } else {
            dcxq = 0.F;
        }
        float dcyq = 0.F;
        if (c3.myq > 1) {
            dcyq = (ycmax - ycmin) / static_cast<float>(c3.myq - 1);
        } else {
            dcyq = 0.F;
        }
        xc(1) = xcmin;
        yc(1) = ycmin;
        // Find XQLEN and YQLEN taken the extreme points that belongs to the frame
        const float xpmin = 1.E09F;
        const float ypmin = 1.E09F;
        const float xpmax = -1.E09F;
        const float ypmax = -1.E09F;

        c1.xpq = xpmin;
        c1.ypq = ypmin;
        c1.xqp = 0.F;
        c1.yqp = 0.F;
        c1.xqlen = xpmax - xpmin;
        c1.yqlen = ypmax - ypmin;
        if (c3.mxq > 1) {
            c3.dxq = (c1.xqlen) / static_cast<float>(c3.mxq - 1);
        } else {
            c3.dxq = 0.F;
        }
        if (c3.myq > 1) {
            c3.dyq = (c1.yqlen) / static_cast<float>(c3.myq - 1);
        } else {
            c3.dyq = 0.F;
        }
        if (m.ocpcomm4.itest >= 120) {
            io.write(m.ocpcomm4.printf,
                     "(' SWOEXC FRAME DATA :',/,' XQLEN      ,YQLEN      ',',MXQ ,MYQ , DCXQ    "
                     ",DCYQ     ,XC(1)    ,YC(1)','    ,DXQ       ,DYQ',/,1X,2(1X,E9.3),2(1X,I4),"
                     "2X,6(1X,E9.3))")
                << c1.xqlen << c1.yqlen << c3.mxq << c3.myq << dcxq << dcyq << xc(1) << yc(1)
                << c3.dxq << c3.dyq;
            io.write(m.ocpcomm4.printf,
                     "('XCMIN        ,XCMAX  ,YCMIN     ,YCMAX    ,XPMIN','   ,XPMAX     ,YPMIN    "
                     ",YPMAX   ',/,8(1X,E9.3),/)")
                << xcmin << xcmax << ycmin << ycmax << xpmin << xpmax << ypmin << ypmax;
        }
        float yy = ycmin - dcyq;
        int ip = 0;
        for (int iyq = 1; iyq <= c3.myq; ++iyq) {
            float xx = xcmin - dcxq;
            yy = yy + dcyq;
            for (int ixq = 1; ixq <= c3.mxq; ++ixq) {
                ip = ip + 1;
                xx = xx + dcxq;
                xc(ip) = xx - static_cast<float>(par.mxf) + 1.F;
                yc(ip) = yy - static_cast<float>(par.myf) + 1.F;
                if (xc(ip) >= -0.01F && xc(ip) <= static_cast<float>(g.mxc - 1) + 0.01F &&
                    yc(ip) >= -0.01F && yc(ip) <= static_cast<float>(g.myc - 1) + 0.01F) {
                    if (kgrpnt(fortran::nint(xc(ip)) + 1, fortran::nint(yc(ip)) + 1) > 1) {
                        float xpp = 0.F;
                        float ypp = 0.F;
                        evalf(m, io, xc(ip) + 1.F, yc(ip) + 1.F, xpp, ypp, xcgrid_, ycgrid_);
                        xp(ip) = xpp;
                        yp(ip) = ypp;
                    } else {
                        xp(ip) = c1.ovexcv(1);
                        yp(ip) = c1.ovexcv(2);
                    }
                } else {
                    xp(ip) = c1.ovexcv(1);
                    yp(ip) = c1.ovexcv(2);
                }
                if (m.ocpcomm4.itest >= 200) {
                    io.write(m.ocpcomm4.prtest, fmt63) << xp(ip) << yp(ip) << xc(ip) << yc(ip);
                }
            }
        }
        return;
    } else if (pstype == 'C' || pstype == 'P' || pstype == 'N' || pstype == 'U') {
        for (int ip = 1; ip <= mip; ++ip) {
            xp(ip) = x(ip);
            yp(ip) = y(ip);
        }
    }

    // transform to computational grid
    if (m.ocpcomm4.itest >= 150 && m.swcomm2.optg == 1) {
        io.write(m.ocpcomm4.prtest, "(' SWOEXC, transf. coeff.:', 8(1X,E12.4))")
            << g.xcp << g.ycp << g.cospc << g.sinpc << g.dx << g.dy;
    }
    // The transformation to computational grid depends on the grid type:
    // regular(1), curvilinear(3)
    for (int ip = 1; ip <= mip; ++ip) {
        if (m.swcomm2.optg == 1) {
            xc(ip) = (g.xcp + xp(ip) * g.cospc + yp(ip) * g.sinpc) / g.dx;
            xc(ip) = xc(ip) - static_cast<float>(par.mxf) + 1.F;
            // repeating grid: XC is shifted to be between 0 and MXC
            if (m.swcomm4.kreptx > 0) {
                xc(ip) = fortran::modulo(xc(ip), static_cast<float>(g.mxc));
            }
            if (g.oned) {
                yc(ip) = 0.F;
            } else {
                yc(ip) = (g.ycp - xp(ip) * g.sinpc + yp(ip) * g.cospc) / g.dy;
                yc(ip) = yc(ip) - static_cast<float>(par.myf) + 1.F;
            }
        } else if (m.swcomm2.optg == 3) {
            const float xpa = xp(ip);
            const float ypa = yp(ip);
            const int itmp1 = g.mxc;
            const int itmp2 = g.myc;
            const int itmp3 = g.mcgrd;
            const int itmp4 = g.ngrbnd;
            const int itmp5 = par.mxf;
            const int itmp6 = par.myf;
            const float rtmp1 = par.xclmin;
            const float rtmp2 = par.xclmax;
            const float rtmp3 = par.yclmin;
            const float rtmp4 = par.yclmax;
            g.mxc = par.mxcgl;
            g.myc = par.mycgl;
            g.mcgrd = par.mcgrdgl;
            g.ngrbnd = par.ngrbgl;
            par.mxf = 1;
            par.myf = 1;
            par.xclmin = g.xcgmin;
            par.xclmax = g.xcgmax;
            par.yclmin = g.ycgmin;
            par.yclmax = g.ycgmax;
            float xca = 0.F;
            float yca = 0.F;
            cvmesh(m, io, xpa, ypa, xca, yca, par.kgrpgl.data(), par.xgrdgl.data(),
                   par.ygrdgl.data(), par.kgrbgl.data());
            g.mxc = itmp1;
            g.myc = itmp2;
            g.mcgrd = itmp3;
            g.ngrbnd = itmp4;
            par.mxf = itmp5;
            par.myf = itmp6;
            par.xclmin = rtmp1;
            par.xclmax = rtmp2;
            par.yclmin = rtmp3;
            par.yclmax = rtmp4;
            xc(ip) = xca - static_cast<float>(par.mxf) + 1.F;
            yc(ip) = yca - static_cast<float>(par.myf) + 1.F;
        }
        if (m.ocpcomm4.itest >= 250) {
            io.write(m.ocpcomm4.prtest, fmt63) << xp(ip) << yp(ip) << xc(ip) << yc(ip);
        }
    }
}

}  // namespace barracuda::swan
