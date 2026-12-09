// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoina.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

void swoina(model::Modules& m, fortran::Io& io, float xc, float yc, const float* ac2_,
            float* acloc_, const int* kgrpnt_, const float* depxy_, const bool* cross_,
            bool& excpt) {
    static int ient = 0;
    strace(m, io, ient, "SWOINA");
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> acloc(acloc_, {mdc, msc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 1> depxy(depxy_, {c3.mcgrd});
    const fortran::ArrayView<const bool, 1> cross(cross_, {4});

    fortran::Array<float, 1> ww({4});
    fortran::Array<int, 1> indx({4});
    fortran::Array<int, 1> jx({4});
    fortran::Array<int, 1> jy({4});

    excpt = false;
    ww.fill(0.F);
    float sumww = 0.F;
    std::fill_n(acloc_, acloc.size(), 0.F);

    int jx1 = static_cast<int>(xc + 3.F) - 2;
    int jx2 = jx1 + 1;
    float sx2 = (xc + 1.F) - static_cast<float>(jx1);
    float sx1 = 1.F - sx2;
    if (m.swcomm4.kreptx == 0) {
        if (sx1 < 0.01F || jx1 == 0) {
            sx1 = 0.F;
            sx2 = 1.F;
            jx1 = std::max(1, jx1);
        }
        if (sx2 < 0.01F || jx1 == mxc) {
            sx2 = 0.F;
            sx1 = 1.F;
            jx2 = std::min(mxc, jx2);
        }
    } else {
        jx1 = 1 + fortran::modulo(jx1 - 1, mxc);
        jx2 = 1 + fortran::modulo(jx2 - 1, mxc);
    }
    int jy1 = 0;
    int jy2 = 0;
    float sy1 = 0.F;
    float sy2 = 0.F;
    if (c3.oned) {
        jy1 = 1;
        jy2 = 1;
        sy1 = 0.5F;
        sy2 = 0.5F;
    } else {
        jy1 = static_cast<int>(yc + 3.F) - 2;
        jy2 = jy1 + 1;
        sy2 = (yc + 1.F) - static_cast<float>(jy1);
        sy1 = 1.F - sy2;
        if (sy1 < 0.01F || jy1 == 0) {
            sy1 = 0.F;
            sy2 = 1.F;
            jy1 = std::max(1, jy1);
        }
        if (sy2 < 0.01F || jy1 == myc) {
            sy2 = 0.F;
            sy1 = 1.F;
            jy2 = std::min(myc, jy2);
        }
    }
    for (int isigm = 1; isigm <= msc; ++isigm) {
        for (int id = 1; id <= mdc; ++id) {
            acloc(id, isigm) = 0.F;
        }
    }
    if (!excpt) {
        jx(1) = jx1;
        jy(1) = jy1;
        ww(1) = sx1 * sy1;
        jx(2) = jx2;
        jy(2) = jy1;
        ww(2) = sx2 * sy1;
        jx(3) = jx1;
        jy(3) = jy2;
        ww(3) = sx1 * sy2;
        jx(4) = jx2;
        jy(4) = jy2;
        ww(4) = sx2 * sy2;
        for (int jc = 1; jc <= 4; ++jc) {
            indx(jc) = kgrpnt(jx(jc), jy(jc));
            if (ww(jc) < 0.01F) {
                ww(jc) = 0.F;
            } else {
                if (indx(jc) <= 1) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
                    ww(jc) = 0.F;
                } else if (depxy(indx(jc)) <= c3.depmin) {
                    excpt = true;
                } else if (cross(jc) && ww(jc) < 0.999F) {
                    ww(jc) = 0.F;
                }
            }
        }
        sumww = 0.F;
        for (int jc = 1; jc <= 4; ++jc) {
            sumww = sumww + ww(jc);
        }
        if (!excpt) {
            if (sumww > 0.01F) {
                for (int jc = 1; jc <= 4; ++jc) {
                    if (ww(jc) > 1.E-6F) {
                        for (int isigm = 1; isigm <= msc; ++isigm) {
                            for (int id = 1; id <= mdc; ++id) {
                                acloc(id, isigm) =
                                    acloc(id, isigm) + ww(jc) * ac2(id, isigm, indx(jc));
                            }
                        }
                    }
                }
                if (sumww < 0.999999F) {
                    for (int isigm = 1; isigm <= msc; ++isigm) {
                        for (int id = 1; id <= mdc; ++id) {
                            acloc(id, isigm) = acloc(id, isigm) / sumww;
                        }
                    }
                }
            } else {
                excpt = true;
            }
        }
    }
    if (m.ocpcomm4.itest >= 10) {
        auto line = io.write(m.ocpcomm4.prtest,
                             "(' SWOINA ', 2F9.3, 4(2X, 2I5, F6.3, 1X, I4, 1X, L1), 2X, F6.3)");
        line << xc << yc;
        for (int jc = 1; jc <= 4; ++jc) {
            line << jx(jc) << jy(jc) << ww(jc) << indx(jc) << cross(jc);
        }
        line << sumww;
    }
}

}  // namespace barracuda::swan
