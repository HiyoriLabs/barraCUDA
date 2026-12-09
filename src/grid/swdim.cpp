// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/swdim.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/svalqi.hpp"
#include "service/cvchek.hpp"

namespace barracuda::swan {

void swdim(model::Modules& m, fortran::Io& io, int* kgrpnt_, const float* depth_, float* xcgrid_,
           float* ycgrid_) {
    static int ient = 0;
    strace(m, io, ient, "SWDIM");
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<float, 2> ycgrid(ycgrid_, {mxc, myc});
    constexpr const char* format811 = "(' X= ', E12.4, '  Y= ', E12.4)";

    for (int ix = 1; ix <= mxc; ++ix) {
        for (int iy = 1; iy <= myc; ++iy) {
            kgrpnt(ix, iy) = 1;
            if (eqreal(m, io, xcgrid(ix, iy), c2.excfld(8))) {
                if (!eqreal(m, io, ycgrid(ix, iy), c2.excfld(9))) {
                    msgerr(m, io, 2, "incorrect grid coordinates");
                    io.write(printf, format811) << xcgrid(ix, iy) << ycgrid(ix, iy);
                }
            } else if (eqreal(m, io, ycgrid(ix, iy), c2.excfld(9))) {
                msgerr(m, io, 2, "incorrect grid coordinates");
                io.write(printf, format811) << xcgrid(ix, iy) << ycgrid(ix, iy);
            } else {
                if (c2.optg == 3) {
                    if (!c2.lxoffs) {
                        c2.xoffs = xcgrid(ix, iy);
                        c2.yoffs = ycgrid(ix, iy);
                        c2.lxoffs = true;
                        xcgrid(ix, iy) = 0.F;
                        ycgrid(ix, iy) = 0.F;
                    } else {
                        xcgrid(ix, iy) = static_cast<float>(static_cast<double>(xcgrid(ix, iy)) -
                                                            static_cast<double>(c2.xoffs));
                        ycgrid(ix, iy) = static_cast<float>(static_cast<double>(ycgrid(ix, iy)) -
                                                            static_cast<double>(c2.yoffs));
                    }
                }
                const float xp = xcgrid(ix, iy);
                const float yp = ycgrid(ix, iy);
                const float dep = svalqi(m, io, xp, yp, 1, depth_, 1, ix, iy);
                if (!eqreal(m, io, dep, c2.excfld(1))) {
                    c3.mcgrd = c3.mcgrd + 1;
                    kgrpnt(ix, iy) = c3.mcgrd;
                }
                if (m.ocpcomm4.itest >= 250 || m.swcomm4.intes >= 30) {
                    io.write(printf, "(2(I3,1X),1X,3(F10.1,1X),5X,I5)")
                        << ix << iy << xp << yp << dep << kgrpnt(ix, iy);
                }
            }
        }
    }
    c2.excfld(8) =
        static_cast<float>(static_cast<double>(c2.excfld(8)) - static_cast<double>(c2.xoffs));
    c2.excfld(9) =
        static_cast<float>(static_cast<double>(c2.excfld(9)) - static_cast<double>(c2.yoffs));
    if (c3.mcgrd <= 1) {
        msgerr(m, io, 3, "No valid grid points found");
    }
    if (m.ocpcomm4.itest >= 60) {
        io.write(printf, "*") << " Offset values in SWDIM:" << c2.xoffs << c2.yoffs << " ; "
                              << c3.mcgrd - 1 << " grid points";
    }

    cvchek(m, io, kgrpnt_, xcgrid_, ycgrid_);

    c3.xcgmin = 1.E09F;
    c3.ycgmin = 1.E09F;
    c3.xcgmax = -1.E09F;
    c3.ycgmax = -1.E09F;
    for (int ix = 1; ix <= mxc; ++ix) {
        for (int iy = 1; iy <= myc; ++iy) {
            if (kgrpnt(ix, iy) > 1) {
                if (xcgrid(ix, iy) < c3.xcgmin) {
                    c3.xcgmin = xcgrid(ix, iy);
                }
                if (ycgrid(ix, iy) < c3.ycgmin) {
                    c3.ycgmin = ycgrid(ix, iy);
                }
                if (xcgrid(ix, iy) > c3.xcgmax) {
                    c3.xcgmax = xcgrid(ix, iy);
                }
                if (ycgrid(ix, iy) > c3.ycgmax) {
                    c3.ycgmax = ycgrid(ix, iy);
                }
            }
        }
    }
    if (c2.optg == 3) {
        c3.xclen = c3.xcgmax - c3.xcgmin;
        c3.yclen = c3.ycgmax - c3.ycgmin;
    }
    if (m.ocpcomm4.itest >= 100) {
        io.write(printf, "*") << " Min and Max X and Y from subr SWDIM" << c3.xcgmin + c2.xoffs
                              << c3.xcgmax + c2.xoffs << c3.ycgmin + c2.yoffs
                              << c3.ycgmax + c2.yoffs;
        io.write(printf, "*") << " Size in X and Y from subr SWDIM" << c3.xclen << c3.yclen;
    }
}

}  // namespace barracuda::swan
