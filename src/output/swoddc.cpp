// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoddc.hpp"

#include <algorithm>
#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

// Fortran's A.EQ.B on strings: the shorter one is padded with blanks.
bool equal(std::string_view a, std::string_view b) {
    const std::size_t n = std::max(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        const char ca = i < a.size() ? a[i] : ' ';
        const char cb = i < b.size() ? b[i] : ' ';
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

}  // namespace

void swoddc(model::Modules& m, fortran::Io& io, const int* opi_, const float* opr_,
            std::string_view psname, char pstype, int& mip, int& mxk, int& myk, float& xnlen,
            float& ynlen, int& mxn, int& myn, float& xpcn, float& ypcn, float& alpcn,
            const float* /*xcgrid_*/, const float* /*ycgrid_*/, std::string_view /*rtype*/) {
    static int ient = 0;
    strace(m, io, ient, "SWODDC");
    const fortran::ArrayView<const int, 1> opi(opi_, {2});
    const fortran::ArrayView<const float, 1> opr(opr_, {5});
    auto& c = m.swcomm1;
    const std::string_view pstype_text(&pstype, 1);

    c.alpq = 0.F;
    c.cospq = 1.F;
    c.sinpq = 0.F;
    c.alcq = 0.F;
    c.coscq = math::cos(c.alcq);
    c.sincq = math::sin(c.alcq);

    if (pstype == 'F') {
        mxk = opi(1);
        myk = opi(2);
        mip = mxk * myk;
        c.xpq = opr(1);
        c.ypq = opr(2);
        c.alpq = opr(5);
        c.cospq = math::cos(c.alpq);
        c.sinpq = math::sin(c.alpq);
        c.xqp = -(c.xpq * c.cospq) - c.ypq * c.sinpq;
        c.yqp = c.xpq * c.sinpq - c.ypq * c.cospq;
        if (eqreal(m, io, c.outpar(4), 1.F)) {
            // directions will be w.r.t. frame coordinate system
            c.alcq = -c.alpq;
        } else {
            // directions will be w.r.t. user coordinate system (default)
            c.alcq = 0.F;
        }
        c.coscq = math::cos(c.alcq);
        c.sincq = math::sin(c.alcq);
        c.dxk = opr(3) / static_cast<float>(mxk - 1);
        if (myk > 1) {
            c.dyk = opr(4) / static_cast<float>(myk - 1);
        } else {
            c.dyk = 0.F;
        }
    } else if (pstype == 'H') {
        mxk = opi(1);
        myk = opi(2);
        mip = mxk * myk;
        c.alpq = opr(5);
        c.cospq = math::cos(c.alpq);
        c.sinpq = math::sin(c.alpq);
        const float xcmax = opr(1);
        const float ycmax = opr(2);
        const float xcmin = opr(3);
        const float ycmin = opr(4);
        // Find XQLEN and YQLEN taken the extreme points that belongs to the frame
        const float xpmin = 1.E09F;
        const float ypmin = 1.E09F;
        const float xpmax = -1.E09F;
        const float ypmax = -1.E09F;

        c.xpq = xpmin;
        c.ypq = ypmin;
        c.xqp = -c.xpq;
        c.yqp = -c.ypq;
        c.alcq = 0.F;
        c.coscq = math::cos(c.alcq);
        c.sincq = math::sin(c.alcq);
        c.dxk = (xpmax - xpmin) / static_cast<float>(mxk - 1);
        if (myk > 1) {
            c.dyk = (ypmax - ypmin) / static_cast<float>(myk - 1);
        } else {
            c.dyk = 0.F;
        }
        xnlen = 0.F;
        ynlen = 0.F;
        mxn = 0;
        myn = 0;
        xpcn = 0.F;
        ypcn = 0.F;
        alpcn = 0.F;
        if (m.swcomm4.ioutes >= 20) {
            io.write(m.ocpcomm4.printf,
                     "('SWODDC :',/,'     MXK ,MYK , XQP     ,YQP       ,DXK','        ,DYK',/,"
                     "2(1X,I5), 4(1X,E9.3))")
                << mxk << myk << c.xqp << c.yqp << c.dxk << c.dyk;
            if (pstype == 'H') {
                io.write(m.ocpcomm4.printf,
                         "(' XCMIN   ,XCMAX    ,YCMIN    ,YCMAX    ,','XPMAX    ,XPMIN :',/,"
                         "6(1X,E9.3))")
                    << xcmin << xcmax << ycmin << ycmax << xpmax << xpmin;
            }
        }
    } else if (pstype == 'C' || pstype == 'P') {
        mxk = 0;
        myk = 0;
        xnlen = 0.F;
        ynlen = 0.F;
        mxn = 0;
        myn = 0;
        xpcn = 0.F;
        ypcn = 0.F;
        alpcn = 0.F;
    } else if (pstype == 'N') {
        // nested grid
        mxk = 0;
        myk = 0;
        xnlen = opr(1);
        ynlen = opr(2);
        xpcn = opr(3);
        ypcn = opr(4);
        alpcn = opr(5);
        mxn = opi(1);
        myn = opi(2);
    } else if (pstype == 'U') {
        mxk = mip;
        myk = 1;
        xnlen = 0.F;
        ynlen = 0.F;
        mxn = 0;
        myn = 0;
        xpcn = 0.F;
        ypcn = 0.F;
        alpcn = 0.F;
    } else {
        io.write(m.ocpcomm4.prtest, "(A)") << " error SWODDC: no PSTYPE defined";
    }

    m.outp_data.lcompgrd = equal(psname, "COMPGRID");

    if (m.ocpcomm4.itest >= 100 || m.swcomm4.ioutes >= 30) {
        io.write(m.ocpcomm4.prtest, "(' Exit SWODDC  ', A16, 2X, A1, 3I6)")
            << psname << pstype_text << mip;
        if (pstype == 'F' || pstype == 'H') {
            io.write(m.ocpcomm4.prtest,
                     "('SWODDC : MXK, MYK,   ALPQ,   DXK,     DYK',/,6X, 2I5, 4(1X,E9.3))")
                << mxk << myk << c.alpq << c.dxk << c.dyk;
        }
    }
}

}  // namespace barracuda::swan
