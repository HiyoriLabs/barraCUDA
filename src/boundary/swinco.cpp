// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "boundary/swinco.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/sshape.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void swinco(model::Modules& m, fortran::Io& io, float* ac2_, const float* compda_,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const float* spcdir_,
            const float* spcsig_, const int* xytst_) {
    static int ient = 0;
    strace(m, io, ient, "SWINCO");
    const model::Ocpcomm4& o4 = m.ocpcomm4;
    const model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::Swcomm4& c4 = m.swcomm4;
    const model::SwanGriddata& gd = m.swangriddata;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::ArrayView<float, 3> ac2(ac2_, {c3.mdc, c3.msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> compda(compda_, {c3.mcgrd, c3.mcmvar});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {fortran::Index{2} * c4.nptst});

    // The fetch: the mean length of the grid over its mean number of meshes.
    float tlen = 0.F;
    if (c4.kspher == 0) {
        tlen = (c3.xclen + c3.yclen) / 2.F;
    } else {
        const float cosyg = math::cos(c3.degrad * (c2.yoffs + (0.5F * (c3.ycgmin + c3.ycgmax))));
        tlen = (c4.lendeg * ((cosyg * c3.xclen) + c3.yclen)) / 2.F;
    }
    float tdxy = static_cast<float>(m.m_parall.mxcgl + m.m_parall.mycgl) / 2.F;
    if (gd.nvertsg != 0) {
        tdxy = static_cast<float>(gd.nvertsg);
    }
    const float fetch = tlen / tdxy;
    c3.sy0 = 3.3F;
    if (o4.itest >= 60 || c4.nptst > 0) {
        io.write(o4.prtest, "(' test SWINCO, fetch:', E12.4)") << fetch;
    }

    // The spectrum at the point of index inx, at (x, y), from its wind.
    const auto initialise = [&](int inx, float x, float y) {
        float wsloc = 0.F;
        float wdloc = 0.F;
        if (c2.varwi) {
            const float wx = compda(inx, c3.jwx2);
            const float wy = compda(inx, c3.jwy2);
            // The local wind speed and direction.
            wsloc = math::sqrt((wx * wx) + (wy * wy));
            if (wx != 0.F || wy != 0.F) {
                wdloc = math::atan2(wy, wx);
            } else {
                wdloc = 0.F;
            }
        } else {
            // A uniform wind.
            wsloc = c3.u10;
            wdloc = c3.wdip;
        }
        if (wsloc > 1.E-10F) {
            // The dimensionless fetch, significant wave height and peak
            // period of Kahma and Calkoen (JPO, 1992), with those of
            // Pierson-Moskowitz as their limits.
            const float fdlss = (c3.grav * fetch) / (wsloc * wsloc);
            // swanmain.f:9266 and 9325: minss, 0.21 the source.
            const float hsdlss = fortran::minss(0.00288F * math::pow(fdlss, 0.45F), 0.21F);
            c3.spparm(1) = (hsdlss * (wsloc * wsloc)) / c3.grav;
            // swanmain.f:9269 and 9328: minss, 1./0.13 the source.
            const float tpdlss = fortran::minss(0.46F * math::pow(fdlss, 0.27F), 1.F / 0.13F);
            c3.spparm(2) = (wsloc * tpdlss) / c3.grav;
            if (c3.spparm(1) < 0.05F) {
                c3.spparm(2) = 2.F;
            }
            c3.spparm(3) = (180.F * wdloc) / c3.pi;
            c3.spparm(4) = 2.F;
            if (c4.testfl) {
                io.write(o4.prtest, "(' test point ',6(1X,E12.4))")
                    << x << y << fdlss << c3.spparm(1) << c3.spparm(2) << c3.spparm(3);
            }
        } else {
            c3.spparm(1) = 0.02F;
            c3.spparm(2) = 2.F;
            c3.spparm(3) = 0.F;
            c3.spparm(4) = 0.F;
        }
        sshape(m, io, &ac2(1, 1, inx), spcsig_, spcdir_, 2, 2);
    };

    // A structured grid: its internal points, those whose neighbours are all
    // in the grid and wet.
    int iy1 = 0;
    int iy2 = 0;
    if (c3.oned) {
        iy1 = 1;
        iy2 = 1;
    } else {
        iy1 = 2;
        iy2 = myc - 1;
    }
    for (int ix = 2; ix <= mxc - 1; ++ix) {
        for (int iy = iy1; iy <= iy2; ++iy) {
            bool intern = true;
            int inx = kgrpnt(ix - 1, iy);
            if (inx <= 1) {
                intern = false;
            }
            inx = kgrpnt(ix + 1, iy);
            if (inx <= 1) {
                intern = false;
            }
            if (!c3.oned) {
                inx = kgrpnt(ix, iy - 1);
                if (inx <= 1) {
                    intern = false;
                }
                inx = kgrpnt(ix, iy + 1);
                if (inx <= 1) {
                    intern = false;
                }
            }
            inx = kgrpnt(ix, iy);
            if (inx <= 1) {
                intern = false;
            }
            if (intern) {
                // The loop's index is SWCOMM4's IPTST.
                c4.testfl = false;
                for (c4.iptst = 1; c4.iptst <= c4.nptst; ++c4.iptst) {
                    if (ix == xytst(2 * c4.iptst - 1) && iy == xytst(2 * c4.iptst)) {
                        c4.testfl = true;
                    }
                }
                initialise(inx, xcgrid(ix, iy), ycgrid(ix, iy));
            }
        }
    }

    // An unstructured grid: its internal, exception and ghost vertices.
    for (int inx = 1; inx <= gd.nverts; ++inx) {
        if (gd.vmark(inx) == 0 || gd.vmark(inx) >= gd.excmark) {
            c4.testfl = false;
            for (c4.iptst = 1; c4.iptst <= c4.nptst; ++c4.iptst) {
                if (inx == xytst(c4.iptst)) {
                    c4.testfl = true;
                }
            }
            initialise(inx, gd.xcugrd(inx), gd.ycugrd(inx));
        }
    }
}

}  // namespace barracuda::swan
