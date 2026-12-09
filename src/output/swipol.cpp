// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swipol.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

void swipol(model::Modules& m, fortran::Io& io, const float* finp_, float excval, const float* xc_,
            const float* yc_, int mip, const bool* cross_, float* foutp_, const int* kgrpnt_,
            const float* dep2_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIPOL");
    }
    const auto& c3 = m.swcomm3;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::ArrayView<const float, 1> finp(finp_, {c3.mcgrd});
    const fortran::ArrayView<float, 1> foutp(foutp_, {mip});
    const fortran::ArrayView<const float, 1> xc(xc_, {mip});
    const fortran::ArrayView<const float, 1> yc(yc_, {mip});
    const fortran::ArrayView<const bool, 2> cross(cross_, {4, mip});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});

    // The corners and weights carry over from point to point into the test
    // output; SWAN leaves them undefined before the first point.
    fortran::Array<double, 1> ww({4});
    fortran::Array<int, 1> jx({4});
    fortran::Array<int, 1> jy({4});
    fortran::Array<int, 1> indx({4});
    int jx1 = 0;
    int jx2 = 0;
    int jy1 = 0;
    int jy2 = 0;

    if (m.ocpcomm4.itest >= 150) {
        io.write(m.ocpcomm4.prtest,
                 "('   XC    , YC  ,', '   JX1, JY1, JX2,  JY2  SX1,  SY1, FOUTP(IP),',"
                 " '    INDX1  INDX2  INDX3  INDX4')");
    }
    for (int ip = 1; ip <= mip; ++ip) {
        if (xc(ip) <= -0.5F || yc(ip) <= -0.5F) {
            // SWAN also zeroes SX1 and SX2 here, which nothing reads.
            foutp(ip) = excval;
            jx1 = 0;
            jy1 = 0;
            jx2 = 0;
            jy2 = 0;
            indx.fill(0);
        } else {
            bool outsid = false;
            foutp(ip) = 0.F;
            jx1 = static_cast<int>(xc(ip) + 3.001F) - 2;
            jx2 = jx1 + 1;
            const float sx2 = (xc(ip) + 1.F) - static_cast<float>(jx1);
            const float sx1 = 1.F - sx2;
            if (jx1 < 0) {
                outsid = true;
            }
            if (m.swcomm4.kreptx == 0) {
                if (jx1 > mxc) {
                    outsid = true;
                }
                if (jx1 == mxc) {
                    jx2 = mxc;
                }
                if (jx1 == 0) {
                    jx1 = 1;
                }
            } else {
                jx1 = 1 + fortran::modulo(jx1 - 1, mxc);
                jx2 = 1 + fortran::modulo(jx2 - 1, mxc);
            }
            float sy1 = 0.F;
            float sy2 = 0.F;
            if (c3.oned) {
                jy1 = 1;
                jy2 = 1;
                sy1 = 0.5F;
                sy2 = 0.5F;
            } else {
                jy1 = static_cast<int>(yc(ip) + 3.001F) - 2;
                jy2 = jy1 + 1;
                sy2 = (yc(ip) + 1.F) - static_cast<float>(jy1);
                sy1 = 1.F - sy2;
                if (jy1 < 0) {
                    outsid = true;
                }
                if (jy1 > myc) {
                    outsid = true;
                }
                if (jy1 == myc) {
                    jy2 = myc;
                }
                if (jy1 == 0) {
                    jy1 = 1;
                }
            }
            if (outsid) {
                foutp(ip) = excval;
            } else {
                jx(1) = jx1;
                jy(1) = jy1;
                ww(1) = static_cast<double>(sx1 * sy1);
                jx(2) = jx2;
                jy(2) = jy1;
                ww(2) = static_cast<double>(sx2 * sy1);
                jx(3) = jx1;
                jy(3) = jy2;
                ww(3) = static_cast<double>(sx1 * sy2);
                jx(4) = jx2;
                jy(4) = jy2;
                ww(4) = static_cast<double>(sx2 * sy2);
                for (int jc = 1; jc <= 4; ++jc) {
                    indx(jc) = kgrpnt(jx(jc), jy(jc));
                    if (ww(jc) < static_cast<double>(0.01F)) {
                        ww(jc) = 0.;
                    } else {
                        if (indx(jc) <=
                            1) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
                            ww(jc) = 0.;
                        } else if (dep2(indx(jc)) <= c3.depmin) {
                            outsid = true;
                        } else if (cross(jc, ip) && ww(jc) < static_cast<double>(0.999F)) {
                            ww(jc) = 0.;
                        }
                    }
                }
                double sumww = 0.;
                for (int jc = 1; jc <= 4; ++jc) {
                    sumww = sumww + ww(jc);
                }
                if (outsid) {
                    foutp(ip) = excval;
                } else {
                    if (sumww > static_cast<double>(0.1F)) {
                        double sum = 0.;
                        for (int jc = 1; jc <= 4; ++jc) {
                            sum = sum + ww(jc) * static_cast<double>(finp(indx(jc)));
                        }
                        foutp(ip) = static_cast<float>(sum / sumww);
                    } else {
                        foutp(ip) = excval;
                    }
                }
            }
        }
        if (m.ocpcomm4.itest >= 150) {
            auto line = io.write(m.ocpcomm4.prtest,
                                 "(2(F7.1,1X),4I5, 4(1X,F5.2), 3X,4(2X,I5), 3X, 4(1X,E9.3))");
            line << xc(ip) << yc(ip) << jx1 << jy1 << jx2 << jy2;
            for (int jc = 1; jc <= 4; ++jc) {
                line << ww(jc);
            }
            for (int jc = 1; jc <= 4; ++jc) {
                line << indx(jc);
            }
            // As in SWAN, a point left of or below the grid has INDX = 0, so
            // this reads FINP(0), outside the array.
            for (int jc = 1; jc <= 4; ++jc) {
                line << finp(indx(jc));
            }
        }
    }
}

}  // namespace barracuda::swan
