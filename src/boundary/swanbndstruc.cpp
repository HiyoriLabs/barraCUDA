// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBndStruc.f90.

#include "boundary/swanbndstruc.hpp"

#include <utility>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {
namespace {

// Appends an output curve of mip points to the output point sets. The
// reference leaves OPI and OPR undefined; here they are zero.
void add_curve(model::OutpData& od, const fortran::Character<8>& psname, int mip,
               const fortran::Array<float, 1>& xs, const fortran::Array<float, 1>& ys) {
    model::Opsdat opstmp;
    opstmp.psname = psname;
    opstmp.pstype = "C";
    opstmp.mip = mip;
    opstmp.xp.allocate({mip});
    opstmp.yp.allocate({mip});
    for (int jj = 1; jj <= mip; ++jj) {
        opstmp.xp(jj) = xs(jj);
        opstmp.yp(jj) = ys(jj);
    }
    if (!od.lops) {
        od.fops.assign(1, opstmp);
        od.lops = true;
    } else {
        od.fops.push_back(std::move(opstmp));
    }
}

}  // namespace

void swanbndstruc(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanBndStruc");
    }
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    model::OutpData& od = m.outp_data;

    fortran::Array<float, 1> xbnd;
    fortran::Array<float, 1> ybnd;
    fortran::Array<float, 1> xsid;
    fortran::Array<float, 1> ysid;
    fortran::Character<8> psname;

    const int nbnd = 2 * (mxc + myc - 2);
    xbnd.allocate({nbnd});
    ybnd.allocate({nbnd});

    int ibnd = 0;
    for (int iside = 1; iside <= 4; ++iside) {
        int ix0 = 0;
        int xstep = 0;
        int iy0 = 0;
        int ystep = 0;
        int lside = 0;
        if (iside == 1) {
            ix0 = 1;
            xstep = 1;
            iy0 = 1;
            ystep = 0;
            lside = mxc;
        } else if (iside == 2) {
            ix0 = mxc;
            xstep = 0;
            iy0 = 1;
            ystep = 1;
            lside = myc;
        } else if (iside == 3) {
            ix0 = mxc;
            xstep = -1;
            iy0 = myc;
            ystep = 0;
            lside = mxc;
        } else {
            ix0 = 1;
            xstep = 0;
            iy0 = myc;
            ystep = -1;
            lside = myc;
        }
        // A side without valid points keeps the arrays of its predecessor.
        if (!xsid.allocated()) {
            xsid.allocate({lside});
        }
        if (!ysid.allocated()) {
            ysid.allocate({lside});
        }
        int ix = ix0;
        int iy = iy0;
        int ispt = 0;
        for (int ii = 1; ii <= lside; ++ii) {
            const float xp = xcgrid(ix, iy);
            const float yp = ycgrid(ix, iy);
            if (!(eqreal(m, io, xp, m.swcomm1.ovexcv(1)) ||
                  eqreal(m, io, yp, m.swcomm1.ovexcv(2)))) {
                ispt = ispt + 1;
                xsid(ispt) = xp;
                ysid(ispt) = yp;
                if (ii < lside) {
                    ibnd = ibnd + 1;
                    xbnd(ibnd) = xp;
                    ybnd(ibnd) = yp;
                }
            }
            if (ystep == 0) {
                ix = ix + xstep;
            } else {
                iy = iy + ystep;
            }
        }
        fortran::write_internal(psname.span(), "(A6, I2.2)") << "BOUND_" << iside;
        const int mip = ispt;
        if (mip > 0) {
            add_curve(od, psname, mip, xsid, ysid);
            xsid.deallocate();
            ysid.deallocate();
            if (c4.itest >= 10) {
                io.write(c4.prtest, "*")
                    << "Output curve " << psname << " with " << mip << " points is generated";
            }
        } else {
            msgerr(m, io, 1, "No output points found in " + psname.str());
        }
    }
    psname = "BOUNDARY";
    const int mip = ibnd;
    if (mip > 0) {
        add_curve(od, psname, mip, xbnd, ybnd);
        if (c4.itest >= 10) {
            io.write(c4.prtest, "*")
                << "Output curve " << psname << " with " << mip << " points is generated";
        }
    } else {
        msgerr(m, io, 1, "No output points found in " + psname.str());
    }
}

}  // namespace barracuda::swan
