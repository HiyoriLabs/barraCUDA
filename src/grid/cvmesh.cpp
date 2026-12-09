// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/cvmesh.hpp"

#include <cmath>
#include <cstdlib>
#include <string_view>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/inmesh.hpp"
#include "grid/newt1d.hpp"
#include "grid/newton.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

constexpr std::string_view kFound =
    "(' CVMESH: (XP,YP)=','(',F12.4,',',F12.4,"
    "'), (XC,YC)=','(',F9.2,',',F9.2,')')";
constexpr std::string_view kOutside =
    "(' CVMESH: (XP,YP)=','(',F12.4,',',F12.4,') is outside grid')";

}  // namespace

void cvmesh(model::Modules& m, fortran::Io& io, float xp, float yp, float& xc, float& yc,
            const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_, const int* kgrbnd_) {
    static int mxitnr = 0;
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "CVMESH");
    }
    const model::Swcomm2& c2 = m.swcomm2;
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int itest = m.ocpcomm4.itest;
    const int printf = m.ocpcomm4.printf;
    const int intes = m.swcomm4.intes;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const int, 1> kgrbnd(kgrbnd_,
                                                  {fortran::Bounds(1, fortran::kAssumedSize)});
    bool findxy = false;

    if (m.swcomm3.oned) {
        newt1d(m, io, xp, yp, xcgrid_, ycgrid_, kgrpnt_, xc, yc, findxy);
        if (!findxy) {
            xc = -99.F;
            yc = -99.F;
            if (itest >= 150 || intes >= 20) {
                io.write(printf, kOutside) << xp + c2.xoffs << yp + c2.yoffs;
            }
        }
        return;
    }

    // The first attempt, from the first grid point.
    xc = 1.F;
    yc = 1.F;
    mxitnr = 5;
    int iter = 0;
    newton(m, io, xp, yp, xcgrid_, ycgrid_, mxitnr, iter, xc, yc, findxy);
    if ((itest >= 150 || intes >= 20) && findxy) {
        io.write(printf, kFound) << xp + c2.xoffs << yp + c2.yoffs << xc << yc;
    }

    if (!findxy) {
        if (inmesh(m, io, xp, yp, xcgrid_, ycgrid_, kgrbnd_)) {
            // The second attempt, from around the wet grid point closest to
            // the point. INMESH finds no point inside a grid without wet
            // points, so SWAN always sets IXMIN and IYMIN here.
            float dismin = 1.E20F;
            int ixmin = 0;
            int iymin = 0;
            for (int ix = 1; ix <= mxc; ++ix) {
                for (int iy = 1; iy <= myc; ++iy) {
                    const int k1 = kgrpnt(ix, iy);
                    if (k1 > 1) {
                        const float xpc1 = xcgrid(ix, iy);
                        const float ypc1 = ycgrid(ix, iy);
                        const float disxy =
                            math::sqrt(((xp - xpc1) * (xp - xpc1)) + ((yp - ypc1) * (yp - ypc1)));
                        if (disxy < dismin) {
                            ixmin = ix;
                            iymin = iy;
                            dismin = disxy;
                        }
                    }
                }
            }
            mxitnr = 20;
            const auto xc0 = static_cast<float>(ixmin);
            const auto yc0 = static_cast<float>(iymin);
            if (itest >= 120) {
                io.write(m.ocpcomm4.prtest,
                         "(' CVMESH 2nd attempt, (XP,YP)=','(',F12.4,',',F12.4,"
                         "'), (XC,YC)=','(',F9.2,',',F9.2,')')")
                    << xp + c2.xoffs << yp + c2.yoffs << xc0 - 1.F << yc0 - 1.F;
            }
            for (int korner = 1; korner <= 4; ++korner) {
                if (korner == 1) {
                    xc = xc0 + 0.2F;
                    yc = yc0 + 0.2F;
                } else if (korner == 2) {
                    xc = xc0 - 0.2F;
                    yc = yc0 + 0.2F;
                } else if (korner == 3) {
                    xc = xc0 - 0.2F;
                    yc = yc0 - 0.2F;
                } else {
                    xc = xc0 + 0.2F;
                    yc = yc0 - 0.2F;
                }
                newton(m, io, xp, yp, xcgrid_, ycgrid_, mxitnr, iter, xc, yc, findxy);
                if (findxy) {
                    if (itest >= 150 || intes >= 20) {
                        io.write(printf, kFound) << xp + c2.xoffs << yp + c2.yoffs << xc << yc;
                    }
                    break;
                }
            }
            if (!findxy && iter >= mxitnr) {
                io.write(printf,
                         "(' search for point with location ', 2F12.4,"
                         "' fails in', I3, ' iterations')")
                    << xp + c2.xoffs << yp + c2.yoffs << mxitnr;
            }
        } else {
            // Scan the outline for a segment that the point is close to,
            // relative to the segment's length; the last one found wins.
            float dismin = 99999.F;
            bool onbnd = false;
            int ix1 = 0;
            int iy1 = 0;
            int ix2 = 0;
            int iy2 = 0;
            // SWAN copies XP2 and YP2 into XP1 and YP1 after any nonzero
            // entry of KGRBND, so a negative first entry, which CGBOUN never
            // writes for a 2-D grid, copies them unset. Such copies are never
            // used; 0 stands in for them.
            float xp1 = 0.F;
            float yp1 = 0.F;
            float xp2 = 0.F;
            float yp2 = 0.F;
            float rellcm = 0.F;
            int ix1m = 0;
            int ix2m = 0;
            int iy1m = 0;
            int iy2m = 0;
            for (int ibnd = 1; ibnd <= m.swcomm3.ngrbnd; ++ibnd) {
                if (ix2 != 0) {
                    ix1 = ix2;
                    iy1 = iy2;
                    xp1 = xp2;
                    yp1 = yp2;
                }
                ix2 = kgrbnd((2 * ibnd) - 1);
                iy2 = kgrbnd(2 * ibnd);
                if (ix2 != 0 && (std::abs(ix2 - ix1) > 1 || std::abs(iy2 - iy1) > 1)) {
                    ix1 = 0;
                }
                if (ix2 > 0) {
                    xp2 = xcgrid(ix2, iy2);
                    yp2 = ycgrid(ix2, iy2);
                    if (ibnd > 1 && ix1 > 0) {
                        // A segment of zero length gives 0/0, and no match.
                        const float slen2 =
                            ((xp2 - xp1) * (xp2 - xp1)) + ((yp2 - yp1) * (yp2 - yp1));
                        const float reldis =
                            std::abs(((xp - xp1) * (yp2 - yp1)) - ((yp - yp1) * (xp2 - xp1))) /
                            slen2;
                        if (reldis < 0.01F) {
                            if (reldis - dismin <= 0.01F) {
                                dismin = reldis;
                                const float relloc =
                                    (((xp - xp1) * (xp2 - xp1)) + ((yp - yp1) * (yp2 - yp1))) /
                                    slen2;
                                if (relloc >= -0.001F && relloc <= 1.001F) {
                                    rellcm = relloc;
                                    if (rellcm < 0.01F) {
                                        rellcm = 0.F;
                                    }
                                    if (rellcm > 0.99F) {
                                        rellcm = 1.F;
                                    }
                                    ix1m = ix1;
                                    ix2m = ix2;
                                    iy1m = iy1;
                                    iy2m = iy2;
                                    onbnd = true;
                                }
                            }
                        }
                    }
                }
            }
            if (!onbnd) {
                xc = -99.F;
                yc = -99.F;
                if (itest >= 150 || intes >= 20) {
                    io.write(printf, kOutside) << xp + c2.xoffs << yp + c2.yoffs;
                }
                return;
            }
            xc = (static_cast<float>(ix1m) + (rellcm * static_cast<float>(ix2m - ix1m))) - 1.F;
            yc = (static_cast<float>(iy1m) + (rellcm * static_cast<float>(iy2m - iy1m))) - 1.F;
            if (itest >= 150 || intes >= 20) {
                io.write(printf,
                         "(' CVMESH: (XP,YP)=','(',F12.4,',',F12.4,"
                         "') is on the boundary, (XC,YC)=(',"
                         "F9.2,',',F9.2,')')")
                    << xp + c2.xoffs << yp + c2.yoffs << xc << yc;
            }
        }
    }

    // The point must lie in a cell whose corner is wet. gfortran addresses
    // KGRPNT(I,J) as element I+(J-1)*MXC of the array without checking I
    // and J against their bounds. After a second attempt that fails, XC and
    // YC still count from 1, so I or J can be one past the last column or
    // row: KGRPNT(MXC+1,J) is KGRPNT(1,J+1). An element beyond the array is
    // undefined in SWAN, and 0 here.
    const int i = static_cast<int>(xc + 3.001F) - 2;
    const int j = static_cast<int>(yc + 3.001F) - 2;
    const fortran::Index n = i + (static_cast<fortran::Index>(j - 1) * mxc);
    const fortran::Index size = static_cast<fortran::Index>(mxc) * myc;
    if ((n >= 1 && n <= size ? kgrpnt_[n - 1] : 0) <= 1) {
        io.write(printf, "(' point with location ',2F12.4,' is not active')")
            << xp + c2.xoffs << yp + c2.yoffs;
        xc = -99.F;
        yc = -99.F;
    }
}

}  // namespace barracuda::swan
