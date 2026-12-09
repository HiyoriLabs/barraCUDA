// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/inmesh.hpp"

#include <cmath>
#include <cstdlib>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

bool inmesh(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, const int* kgrbnd_) {
    static int ient = 0;
    strace(m, io, ient, "INMESH");
    const model::Swcomm2& c2 = m.swcomm2;
    const model::MParall& par = m.m_parall;
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int ngrbnd = m.swcomm3.ngrbnd;
    const int prtest = m.ocpcomm4.prtest;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const int, 1> kgrbnd(kgrbnd_,
                                                  {fortran::Bounds(1, fortran::kAssumedSize)});

    if (xp < par.xclmin || xp > par.xclmax || yp < par.yclmin || yp > par.yclmax) {
        if (m.ocpcomm4.itest >= 70) {
            io.write(prtest, "(1X, 2F12.4, ' is outside region ', 4F12.4)")
                << xp + c2.xoffs << yp + c2.yoffs << par.xclmin + c2.xoffs << par.xclmax + c2.xoffs
                << par.yclmin + c2.yoffs << par.yclmax + c2.yoffs;
        }
        return false;
    }

    if (ngrbnd <= 0) {
        msgerr(m, io, 3, "grid outline not yet determined");
        // SWAN returns without setting INMESH, so its value is undefined.
        return false;
    }

    int numcrs = 0;
    int ix1 = 0;
    int iy1 = 0;
    int ix2 = 0;
    int iy2 = 0;
    float reldis = -1.F;
    // SWAN copies XP2 and YP2 into XP1 and YP1 after any nonzero entry of
    // KGRBND, so a negative first entry, which CGBOUN never writes for a 2-D
    // grid, copies them unset. Such copies are never used; 0 stands in for
    // them.
    float xp1 = 0.F;
    float yp1 = 0.F;
    float xp2 = 0.F;
    float yp2 = 0.F;

    for (int ibnd = 1; ibnd <= ngrbnd + 1; ++ibnd) {
        if (ix2 != 0) {
            ix1 = ix2;
            iy1 = iy2;
            xp1 = xp2;
            yp1 = yp2;
        }
        if (ibnd > ngrbnd) {
            ix2 = kgrbnd((2 * 1) - 1);
            iy2 = kgrbnd(2 * 1);
        } else {
            ix2 = kgrbnd((2 * ibnd) - 1);
            iy2 = kgrbnd(2 * ibnd);
        }
        if (ix2 != 0 && (std::abs(ix2 - ix1) > 1 || std::abs(iy2 - iy1) > 1)) {
            ix1 = 0;
        }
        if (ix2 > 0) {
            xp2 = xcgrid(ix2, iy2);
            yp2 = ycgrid(ix2, iy2);
            if (m.ocpcomm4.itest >= 180) {
                io.write(prtest, "(' boundary point ', 2F12.4)")
                    << xp2 + c2.xoffs << yp2 + c2.yoffs;
            }
            if (ibnd > 1 && ix1 > 0) {
                if ((xp1 > xp && xp2 <= xp) || (xp1 <= xp && xp2 > xp)) {
                    if (yp1 > yp || yp2 > yp) {
                        // The y coordinate of the crossing point, and its
                        // distance from the point relative to the length of
                        // the segment.
                        const float yps = yp1 + (((xp - xp1) * (yp2 - yp1)) / (xp2 - xp1));
                        const float reldo = reldis;
                        reldis = std::abs(yp - yps) / math::sqrt(((xp2 - xp1) * (xp2 - xp1)) +
                                                                 ((yp2 - yp1) * (yp2 - yp1)));
                        if (yps > yp && std::abs(reldis - reldo) > 0.1F) {
                            numcrs = numcrs + 1;
                            if (m.ocpcomm4.itest >= 70) {
                                io.write(prtest, "(' crossing ', I1, ' point ', 3F12.4)")
                                    << numcrs << xp + c2.xoffs << yp + c2.yoffs << yps + c2.yoffs;
                            }
                        }
                    }
                }
            }
        }
    }
    return fortran::mod(numcrs, 2) == 1;
}

}  // namespace barracuda::swan
