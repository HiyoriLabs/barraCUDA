// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/newton.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void newton(model::Modules& m, fortran::Io& io, float xp, float yp, const float* xcgrid_,
            const float* ycgrid_, int mxitnr, int& iter, float& xc, float& yc, bool& find) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "NEWTON");
    }
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int printf = m.ocpcomm4.printf;
    // gfortran addresses XCGRID(I,J) as element I+(J-1)*MXC of the array
    // without checking I and J against their bounds. CVMESH starts NEWTON
    // 0.2 below a grid point, so a guess next to the first column gives
    // I1 = 0, and XCGRID(0,J) is XCGRID(MXC,J-1). An element outside the
    // array is undefined in SWAN, and 0 here.
    const fortran::Index size = static_cast<fortran::Index>(mxc) * myc;
    const auto element = [mxc, size](const float* grid, int i, int j) {
        const fortran::Index n = i + (static_cast<fortran::Index>(j - 1) * mxc);
        return n >= 1 && n <= size ? grid[n - 1] : 0.F;
    };
    const auto xcgrid = [&](int i, int j) { return element(xcgrid_, i, j); };
    const auto ycgrid = [&](int i, int j) { return element(ycgrid_, i, j); };

    float dxc = 1000.F;
    float dyc = 1000.F;
    const float toldc = 0.001F;
    find = false;

    if (m.ocpcomm4.itest >= 200) {
        io.write(printf, "*") << " Coordinates in subroutine NEWTON ";
        for (int j = 1; j <= myc; ++j) {
            for (int i = 1; i <= mxc; ++i) {
                io.write(printf, "(2(2X,I5),2(2X,E12.4))")
                    << i << j << xcgrid(i, j) << ycgrid(i, j);
            }
        }
    }

    for (int k = 1; k <= mxitnr; ++k) {
        iter = k;
        int i1 = static_cast<int>(xc);
        int j1 = static_cast<int>(yc);
        if (i1 == mxc) {
            i1 = i1 - 1;
        }
        if (j1 == myc) {
            j1 = j1 - 1;
        }
        const int i2 = i1 + 1;
        const int j2 = j1 + 1;
        const auto fj1 = static_cast<float>(j1);
        const auto fi1 = static_cast<float>(i1);
        const auto fj2 = static_cast<float>(j2);
        const auto fi2 = static_cast<float>(i2);

        const float xvc =
            ((yc - fj1) * (((xc - fi1) * xcgrid(i2, j2)) + ((fi2 - xc) * xcgrid(i1, j2)))) +
            ((fj2 - yc) * (((xc - fi1) * xcgrid(i2, j1)) + ((fi2 - xc) * xcgrid(i1, j1))));
        const float yvc =
            ((yc - fj1) * (((xc - fi1) * ycgrid(i2, j2)) + ((fi2 - xc) * ycgrid(i1, j2)))) +
            ((fj2 - yc) * (((xc - fi1) * ycgrid(i2, j1)) + ((fi2 - xc) * ycgrid(i1, j1))));
        const float dxdxc = ((yc - fj1) * (xcgrid(i2, j2) - xcgrid(i1, j2))) +
                            ((fj2 - yc) * (xcgrid(i2, j1) - xcgrid(i1, j1)));
        const float dxdyc = ((xc - fi1) * (xcgrid(i2, j2) - xcgrid(i2, j1))) +
                            ((fi2 - xc) * (xcgrid(i1, j2) - xcgrid(i1, j1)));
        const float dydxc = ((yc - fj1) * (ycgrid(i2, j2) - ycgrid(i1, j2))) +
                            ((fj2 - yc) * (ycgrid(i2, j1) - ycgrid(i1, j1)));
        const float dydyc = ((xc - fi1) * (ycgrid(i2, j2) - ycgrid(i2, j1))) +
                            ((fi2 - xc) * (ycgrid(i1, j2) - ycgrid(i1, j1)));

        if (m.ocpcomm4.itest >= 150) {
            io.write(printf,
                     "(' NEWTON  iter=', I2, ' (XC,YC)=', 2(1X,F10.2),/,"
                     "' (XP,YP)=', 2(1X,F10.2),"
                     "'  X,Y(XC,YC) = ', 2(1X,F10.2))")
                << k << xc - 1.F << yc - 1.F << xp << yp << xvc << yvc;
        }
        if (m.ocpcomm4.itest >= 180) {
            io.write(printf,
                     "(' NEWTON grid coord:', 8(1x, F10.0), /"
                     "'        deriv=', 4(1X,F10.2))")
                << xcgrid(i1, j1) << xcgrid(i1, j2) << xcgrid(i2, j1) << xcgrid(i2, j2)
                << ycgrid(i1, j1) << ycgrid(i1, j2) << ycgrid(i2, j1) << ycgrid(i2, j2) << dxdxc
                << dxdyc << dydxc << dydyc;
        }

        // Solve the linearised equations for the step.
        const float dden = (dxdxc * dydyc) - (dydxc * dxdyc);
        const float dxp = xp - xvc;
        const float dyp = yp - yvc;
        if (dden != 0.F) {
            dxc = ((dydyc * dxp) - (dxdyc * dyp)) / dden;
            dyc = (-(dydxc * dxp) + (dxdxc * dyp)) / dden;
        }

        xc = xc + dxc;
        yc = yc + dyc;

        // A guess outside the grid moves to its nearest edge.
        if (xc < 1.F) {
            xc = 1.F;
        }
        if (yc < 1.F) {
            yc = 1.F;
        }
        if (xc > static_cast<float>(mxc)) {
            xc = static_cast<float>(mxc);
        }
        if (yc > static_cast<float>(myc)) {
            yc = static_cast<float>(myc);
        }

        if (m.ocpcomm4.itest >= 120 || m.swcomm4.intes >= 50 || m.swcomm4.ioutes >= 50) {
            io.write(printf, "(' (DXC,DYC)=', 2(1X,F10.2), ' (XC,YC)=', 2(1X,F10.2))")
                << dxc << dyc << xc - 1.F << yc - 1.F;
        }

        if (std::abs(dxc) <= toldc && std::abs(dyc) <= toldc) {
            find = true;
            xc = xc - 1.F;
            yc = yc - 1.F;
            return;
        }
    }
}

}  // namespace barracuda::swan
