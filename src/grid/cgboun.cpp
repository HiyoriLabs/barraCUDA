// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/cgboun.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/pvalid.hpp"
#include "grid/separarea.hpp"
#include "grid/validbp.hpp"

namespace barracuda::swan {

void cgboun(model::Modules& m, fortran::Io& io, int* kgrpnt_, int* kgrbnd_) {
    static int ient = 0;
    strace(m, io, ient, "CGBOUN");
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int ngrbgl = m.m_parall.ngrbgl;
    const int printf = m.ocpcomm4.printf;
    int& mcgrd = m.swcomm3.mcgrd;
    int& ngrbnd = m.swcomm3.ngrbnd;
    const fortran::ArrayView<int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<int, 1> kgrbnd(kgrbnd_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const auto valid = [&](int ix, int iy) { return pvalid(m, io, ix, iy, kgrpnt_); };
    const auto valid_boundary = [&](int ix, int iy, int& wnp) {
        return validbp(m, io, ix, iy, kgrpnt_, wnp);
    };

    if (m.swcomm3.oned) {
        // The loops go on past the first wet point, so KGRBND(1) ends as the
        // last wet point and KGRBND(3) as the first.
        kgrbnd(1) = -1;
        kgrbnd(2) = 1;
        for (int ixc = 1; ixc <= mxc; ++ixc) {
            if (kgrpnt(ixc, 1) > 1) {
                kgrbnd(1) = ixc;
            }
        }
        if (kgrbnd(1) < 0) {
            msgerr(m, io, 3, "No valid gridpoint defined");
        }
        kgrbnd(3) = -1;
        kgrbnd(4) = 1;
        for (int ixc = mxc; ixc >= 1; --ixc) {
            if (kgrpnt(ixc, 1) > 1) {
                kgrbnd(3) = ixc;
            }
        }
        ngrbnd = 2;
    } else {
        fortran::Array<int, 2> kgrpntnew;
        fortran::Array<int, 1> scannd;
        kgrpntnew.allocate({mxc, myc});
        scannd.allocate({mcgrd});
        ngrbnd = 0;
        for (int icgrd = 1; icgrd <= mcgrd; ++icgrd) {
            scannd(icgrd) = 0;
        }
        const int mcgrdold = mcgrd;
        int idir = 0;
        int wnp = 0;
        // SWAN passes IXNEW and IYNEW, the last point of the previous
        // outline, to SEPARAREA at the start of an outline. Before the first
        // outline they are undefined; that is reachable only with NGRBGL
        // nonzero, and 0 stands in for them.
        int ixnew = 0;
        int iynew = 0;
        for (int ixc = 1; ixc <= mxc; ++ixc) {
            for (int iyc = 1; iyc <= myc; ++iyc) {
                const int icgrd = kgrpnt(ixc, iyc);
                if (icgrd <= 1) {
                    continue;
                }
                if (ngrbgl == 0) {
                    if (!valid_boundary(ixc, iyc, wnp) ||
                        (!valid_boundary(ixc - 1, iyc, wnp) && !valid_boundary(ixc + 1, iyc, wnp) &&
                         !valid_boundary(ixc, iyc - 1, wnp) &&
                         !valid_boundary(ixc, iyc + 1, wnp))) {
                        kgrpnt(ixc, iyc) = 1;
                        mcgrd = mcgrd - 1;
                        scannd(icgrd) = 1;
                        msgerr(m, io, 1, "Point removed from computational grid");
                        io.write(printf,
                                 "('Point with index (', I6, ',', I6,') was ',"
                                 "'removed from computational grid, because ',"
                                 "'it is part of a 1D configuration or 1D ',"
                                 "'connection.')")
                            << ixc << iyc;
                    }
                }
                if (scannd(icgrd) != 0) {
                    continue;
                }
                if (!valid(ixc - 1, iyc) && valid_boundary(ixc, iyc, wnp)) {
                    int ixold = ixc;
                    int iyold = iyc;
                    ngrbnd = ngrbnd + 1;
                    kgrbnd((2 * ngrbnd) - 1) = ixold;
                    kgrbnd(2 * ngrbnd) = iyold;
                    scannd(kgrpnt(ixold, iyold)) = 1;
                    idir = 4;
                    if (wnp == 3) {
                        separarea(m, io, ixnew, iynew, kgrpnt_, idir);
                    }
                    while (true) {
                        if (idir == 1) {
                            ixnew = ixold + 1;
                            iynew = iyold;
                        } else if (idir == 2) {
                            ixnew = ixold;
                            iynew = iyold + 1;
                        } else if (idir == 3) {
                            ixnew = ixold - 1;
                            iynew = iyold;
                        } else if (idir == 4) {
                            ixnew = ixold;
                            iynew = iyold - 1;
                        }
                        if (valid(ixnew, iynew) && valid_boundary(ixnew, iynew, wnp)) {
                            if (scannd(kgrpnt(ixnew, iynew)) >= 1) {
                                break;
                            }
                            ngrbnd = ngrbnd + 1;
                            kgrbnd((2 * ngrbnd) - 1) = ixnew;
                            kgrbnd(2 * ngrbnd) = iynew;
                            scannd(kgrpnt(ixnew, iynew)) = 1;
                            ixold = ixnew;
                            iyold = iynew;
                            idir = idir - 1;
                            if (wnp == 3) {
                                separarea(m, io, ixnew, iynew, kgrpnt_, idir);
                            }
                            if (idir == 0) {
                                idir = 4;
                            }
                        } else {
                            idir = idir + 1;
                            if (!valid_boundary(ixnew, iynew, wnp) && valid(ixnew, iynew) &&
                                ngrbgl == 0) {
                                kgrpnt(ixnew, iynew) = 1;
                                mcgrd = mcgrd - 1;
                                msgerr(m, io, 1, "Point removed from computational grid");
                                io.write(printf,
                                         "('Point with index (', I6 ,',',  I6,') ',"
                                         "'was removed from computational grid ',"
                                         "'because it is an isolated wet point ',"
                                         "'or is part of a 1D configuration or ',"
                                         "'1D connection.')")
                                    << ixnew << iynew;
                                scannd(kgrpnt(ixnew, iynew)) = 1;
                            }
                            if (idir == 5) {
                                idir = 1;
                            }
                        }
                    }
                    ngrbnd = ngrbnd + 1;
                    kgrbnd((2 * ngrbnd) - 1) = 0;
                    kgrbnd(2 * ngrbnd) = 0;
                }
            }
        }
        if (mcgrd != mcgrdold) {
            int mcgrdnew = 1;
            for (int ixc = 1; ixc <= mxc; ++ixc) {
                for (int iyc = 1; iyc <= myc; ++iyc) {
                    if (kgrpnt(ixc, iyc) != 1) {
                        mcgrdnew = mcgrdnew + 1;
                        kgrpntnew(ixc, iyc) = mcgrdnew;
                    } else {
                        kgrpntnew(ixc, iyc) = 1;
                    }
                }
            }
            mcgrd = mcgrdnew;
            for (int ixc = 1; ixc <= mxc; ++ixc) {
                for (int iyc = 1; iyc <= myc; ++iyc) {
                    kgrpnt(ixc, iyc) = kgrpntnew(ixc, iyc);
                }
            }
        }
        kgrpntnew.deallocate();
        scannd.deallocate();
    }
}

}  // namespace barracuda::swan
