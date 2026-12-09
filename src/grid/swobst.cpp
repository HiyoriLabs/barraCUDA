// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/swobst.hpp"

#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/tcross.hpp"

namespace barracuda::swan {

void swobst(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, int* cross_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWOBST");
    }
    const auto& c3 = m.swcomm3;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<int, 2> cross(cross_, {2, c3.mcgrd});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const int printf = m.ocpcomm4.printf;

    // TCROSS's verdict on whether the grid point lies on the obstacle, which
    // SWOBST does not use.
    bool xonobst = false;
    if (c3.numobs > 0) {
        const auto& obstacles = m.m_obsta.fobstac;
        for (int jj = 1; jj <= c3.numobs; ++jj) {
            const model::Obstdat& cobst = obstacles[static_cast<std::size_t>(jj - 1)];
            const int numcor = cobst.ncrpts;
            if (m.ocpcomm4.itest >= 120) {
                io.write(printf, "( ' Obstacle number : ', I4,'  has ',I4,' corners')")
                    << jj << numcor;
            }
            float x3 = cobst.xcrp(1);
            float y3 = cobst.ycrp(1);
            if (m.ocpcomm4.itest >= 120) {
                io.write(printf, "(' Corner number:', I4,'    XP: ',E10.4,' YP: ',E11.4)")
                    << 1 << x3 << y3;
            }
            for (int jp = 2; jp <= numcor; ++jp) {
                const float x4 = cobst.xcrp(jp);
                const float y4 = cobst.ycrp(jp);
                if (m.ocpcomm4.itest >= 120) {
                    io.write(printf, "(' Corner number:', I4,'    XP: ',E10.4,' YP: ',E11.4)")
                        << jp << x4 << y4;
                }
                for (int ix = 1; ix <= mxc; ++ix) {
                    for (int iy = 1; iy <= myc; ++iy) {
                        const int icc = kgrpnt(ix, iy);
                        if (icc > 1) {
                            const float x1 = xcgrid(ix, iy);
                            const float y1 = ycgrid(ix, iy);
                            for (int ilink = 1; ilink <= 2; ++ilink) {
                                float x2 = 0.F;
                                float y2 = 0.F;
                                int icgrd = 0;
                                if (ilink == 1 && ix > 1) {
                                    x2 = xcgrid(ix - 1, iy);
                                    y2 = ycgrid(ix - 1, iy);
                                    icgrd = kgrpnt(ix - 1, iy);
                                } else if (ilink == 2 && iy > 1) {
                                    x2 = xcgrid(ix, iy - 1);
                                    y2 = ycgrid(ix, iy - 1);
                                    icgrd = kgrpnt(ix, iy - 1);
                                }
                                if (icgrd > 1) {
                                    if (tcross(m, io, x1, x2, x3, x4, y1, y2, y3, y4, xonobst)) {
                                        cross(ilink, icc) = jj;
                                    }
                                }
                            }
                        }
                    }
                }
                x3 = x4;
                y3 = y4;
            }
            if (static_cast<std::size_t>(jj) == obstacles.size()) {
                break;
            }
        }
    }
}

}  // namespace barracuda::swan
