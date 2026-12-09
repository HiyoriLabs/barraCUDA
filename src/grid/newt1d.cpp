// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/newt1d.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void newt1d(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, float& xc, float& yc, bool& find) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "NEWT1D");
    }
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});

    if (m.ocpcomm4.itest >= 120) {
        const int prtest = m.ocpcomm4.prtest;
        io.write(prtest, "*") << " Coordinates in subroutine NEWT1D ";
        for (int i = 1; i <= mxc; ++i) {
            io.write(prtest, "(2X,I5,2(2X,E12.4))")
                << i << xcgrid(i, 1) + m.swcomm2.xoffs << ycgrid(i, 1) + m.swcomm2.yoffs;
        }
    }

    find = false;
    for (int ix = 2; ix <= mxc; ++ix) {
        if (kgrpnt(ix - 1, 1) <= 1 || kgrpnt(ix, 1) <= 1) {
            continue;
        }
        const float x1 = xcgrid(ix - 1, 1);
        const float y1 = ycgrid(ix - 1, 1);
        const float x2 = xcgrid(ix, 1);
        const float y2 = ycgrid(ix, 1);
        // Both ends of the step are wet: does (XP,YP) project onto the step?
        const float delx = x2 - x1;
        const float dely = y2 - y1;
        const float rs =
            (((xp - x1) * delx) + ((yp - y1) * dely)) / ((delx * delx) + (dely * dely));
        if (rs >= 0.F && rs <= 1.F) {
            find = true;
            xc = static_cast<float>(ix - 2) + rs;
            yc = 0.F;
            return;
        }
    }
}

}  // namespace barracuda::swan
