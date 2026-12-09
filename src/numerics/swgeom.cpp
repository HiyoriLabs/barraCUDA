// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/swgeom.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swgeom(model::Sweep& m, fortran::Io& io, float* rdx_, float* rdy_,
                         const float* xcgrid_, const float* ycgrid_, int swpdir) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWGEOM");
    }
    auto& c3 = m.swcomm3;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<float, 1> rdy(rdy_, {micmax});

    float dx1 = 0.F;
    float dy1 = 0.F;
    // SWAN leaves DX2 and DY2 undefined for a one-dimensional computation on
    // a grid read from file when swpdir is not 1 to 4.
    float dx2 = 0.F;
    float dy2 = 0.F;
    if (m.swcomm4.kreptx > 0) {
        if (swpdir == 1 || swpdir == 4) {
            dx1 = c3.dx * c3.cospc;
            dy1 = c3.dx * c3.sinpc;
        } else {
            dx1 = -(c3.dx * c3.cospc);
            dy1 = -(c3.dx * c3.sinpc);
        }
        if (c3.oned) {
            const float virt = 1.E6F;
            if (swpdir == 1 || swpdir == 3) {
                dx2 = -(virt * dy1);
                dy2 = virt * dx1;
            } else {
                dx2 = virt * dy1;
                dy2 = -(virt * dx1);
            }
        } else {
            if (swpdir <= 2) {
                dx2 = -(c3.dy * c3.sinpc);
                dy2 = c3.dy * c3.cospc;
            } else {
                dx2 = c3.dy * c3.sinpc;
                dy2 = -(c3.dy * c3.cospc);
            }
        }
    } else {
        dx1 = xcgrid(c3.ixcgrd(1), c3.iycgrd(1)) - xcgrid(c3.ixcgrd(2), c3.iycgrd(2));
        dy1 = ycgrid(c3.ixcgrd(1), c3.iycgrd(1)) - ycgrid(c3.ixcgrd(2), c3.iycgrd(2));
        if (c3.oned) {
            const float virt = 1.E6F;
            if (swpdir == 1 || swpdir == 3) {
                dx2 = -(virt * dy1);
                dy2 = virt * dx1;
            } else if (swpdir == 2 || swpdir == 4) {
                dx2 = virt * dy1;
                dy2 = -(virt * dx1);
            }
        } else {
            dx2 = xcgrid(c3.ixcgrd(1), c3.iycgrd(1)) - xcgrid(c3.ixcgrd(3), c3.iycgrd(3));
            dy2 = ycgrid(c3.ixcgrd(1), c3.iycgrd(1)) - ycgrid(c3.ixcgrd(3), c3.iycgrd(3));
        }
    }

    const float det = (dy2 * dx1) - (dy1 * dx2);
    rdx(1) = dy2 / det;
    rdy(1) = -(dx2 / det);
    rdx(2) = -(dy1 / det);
    rdy(2) = dx1 / det;

    if (m.swcomm4.kspher > 0) {
        for (int ic = 1; ic <= c3.icmax; ++ic) {
            if (c3.kcgrd(ic) == 1) {
                continue;
            }
            c3.coslat(ic) =
                math::cos(c3.degrad * (ycgrid(c3.ixcgrd(ic), c3.iycgrd(ic)) + m.swcomm2.yoffs));
        }
        for (int ixy = 1; ixy <= 2; ++ixy) {
            rdy(ixy) = rdy(ixy) / m.swcomm4.lendeg;
            rdx(ixy) = rdx(ixy) / (c3.coslat(1) * m.swcomm4.lendeg);
        }
    }

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 30) {
        const int printf = m.ocpcomm4.printf;
        io.write(printf,
                 "(' ...POINTS IN STENCIL IN SUBROUTINE SWGEOM...',"
                 "/,'Point: IC,  Ix,  Iy, INDEX,        Xc,        Yc')");
        for (int ic = 1; ic <= 3; ++ic) {
            io.write(printf, "(3(1X,I4),3X,I5,5X,F10.2,4X,F10.2)")
                << ic << c3.ixcgrd(ic) + m.m_parall.mxf - 1 << c3.iycgrd(ic) + m.m_parall.myf - 1
                << c3.kcgrd(ic) << xcgrid(c3.ixcgrd(ic), c3.iycgrd(ic))
                << ycgrid(c3.ixcgrd(ic), c3.iycgrd(ic));
        }
        io.write(printf, "('  DET,       RDX1,      RDX2,      RDY1,     RDY2',/,5(E10.4,1X))")
            << det << rdx(1) << rdx(2) << rdy(1) << rdy(2);
    }
}

}  // namespace barracuda::swan
