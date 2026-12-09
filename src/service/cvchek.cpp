// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/cvchek.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void cvchek(model::Modules& m, fortran::Io& io, const int* kgrpnt_, const float* xcgrid_,
            const float* ycgrid_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "CVCHEK");
    }
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int printf = m.ocpcomm4.printf;
    const float xoffs = m.swcomm2.xoffs;
    const float yoffs = m.swcomm2.yoffs;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    constexpr const char* format7 = "(4X,I5,1X,I5,3X,I4,5X,F10.2,4X,F10.2)";
    constexpr const char* format112 = "(3(1X, 2I3, 2(1X, F14.4)))";

    if (m.ocpcomm4.itest >= 150 || m.swcomm4.intes >= 30) {
        io.write(printf,
                 "(/,' ... Subroutine CVCHEK...',"
                 "/,2X,'POINT( IX, IY),  INDEX,      COORDX,       COORDY')");
        // SWAN also counts the points in ICON, which nothing reads.
        for (int iiy = 1; iiy <= myc; ++iiy) {
            for (int iix = 1; iix <= mxc; ++iix) {
                io.write(printf, format7) << iix - 1 << iiy - 1 << kgrpnt(iix, iiy)
                                          << xcgrid(iix, iiy) + xoffs << ycgrid(iix, iiy) + yoffs;
            }
        }
    }

    bool first = true;
    for (int ix = 1; ix <= mxc - 1; ++ix) {
        for (int iy = 1; iy <= myc - 1; ++iy) {
            for (int iside = 1; iside <= 4; ++iside) {
                int ix1 = 0;
                int iy1 = 0;
                int ix2 = 0;
                int iy2 = 0;
                int ix3 = 0;
                int iy3 = 0;
                if (iside == 1) {
                    ix1 = ix;
                    iy1 = iy;
                    ix2 = ix + 1;
                    iy2 = iy;
                    ix3 = ix + 1;
                    iy3 = iy + 1;
                } else if (iside == 2) {
                    ix1 = ix + 1;
                    iy1 = iy;
                    ix2 = ix + 1;
                    iy2 = iy + 1;
                    ix3 = ix;
                    iy3 = iy + 1;
                } else if (iside == 3) {
                    ix1 = ix + 1;
                    iy1 = iy + 1;
                    ix2 = ix;
                    iy2 = iy + 1;
                    ix3 = ix;
                    iy3 = iy;
                } else if (iside == 4) {
                    ix1 = ix;
                    iy1 = iy + 1;
                    ix2 = ix;
                    iy2 = iy;
                    ix3 = ix + 1;
                    iy3 = iy;
                }
                const int k1 = kgrpnt(ix1, iy1);
                const float xc1 = xcgrid(ix1, iy1);
                const float yc1 = ycgrid(ix1, iy1);
                const int k2 = kgrpnt(ix2, iy2);
                const float xc2 = xcgrid(ix2, iy2);
                const float yc2 = ycgrid(ix2, iy2);
                const int k3 = kgrpnt(ix3, iy3);
                const float xc3 = xcgrid(ix3, iy3);
                const float yc3 = ycgrid(ix3, iy3);
                float det = 0.F;
                if (k1 >= 2 && k2 >= 2 && k3 >= 2) {
                    det = ((xc3 - xc1) * (yc2 - yc1)) - ((yc3 - yc1) * (xc2 - xc1));
                    if (det == 0.F) {
                        msgerr(m, io, 2, "3 comp. grid points on one line");
                        io.write(printf, format112)
                            << ix1 - 1 << iy1 - 1 << xc1 + xoffs << yc1 + yoffs << ix2 - 1
                            << iy2 - 1 << xc2 + xoffs << yc2 + yoffs << ix3 - 1 << iy3 - 1
                            << xc3 + xoffs << yc3 + yoffs;
                    }
                    if (first) {
                        first = false;
                        if (det > 0.F) {
                            m.swcomm2.cvleft = false;
                        } else {
                            m.swcomm2.cvleft = true;
                        }
                    }
                    if ((m.swcomm2.cvleft && det > 0.F) || (!m.swcomm2.cvleft && det < 0.F)) {
                        msgerr(m, io, 2, "Grid angle <0 or >180 degrees");
                        io.write(printf, format112)
                            << ix1 - 1 << iy1 - 1 << xc1 + xoffs << yc1 + yoffs << ix2 - 1
                            << iy2 - 1 << xc2 + xoffs << yc2 + yoffs << ix3 - 1 << iy3 - 1
                            << xc3 + xoffs << yc3 + yoffs;
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
