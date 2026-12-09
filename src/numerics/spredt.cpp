// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/spredt.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void spredt(model::Sweep& m, fortran::Io& io, int swpdir, float* ac2_,
                         const float* cax_, const float* cay_, const int* idcmin_,
                         const int* idcmax_, int isstop, const bool* anybin_, const float* xcgrid_,
                         const float* ycgrid_, const float* rdx_, const float* rdy_,
                         const float* obredf_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax,
                                                                  const StencilVelocities& cay)) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SPREDT");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
#ifndef BARRACUDA_DEVICE_FAST
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
#endif
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<const float, 3> obredf(obredf_, {mdc, msc, 2});
    const auto& kcgrd = c3.kcgrd;
    const auto& ixcgrd = c3.ixcgrd;
    const auto& iycgrd = c3.iycgrd;

    if (c2.optg == 3 && c2.ccurv) {
        // A curvilinear grid: the equation is solved as on a rectangular
        // grid, so that every bin is filled.
        float idx = 1.F / (xcgrid(ixcgrd(1), iycgrd(1)) - xcgrid(ixcgrd(2), iycgrd(2)));
        float idy = 1.F / (ycgrid(ixcgrd(1), iycgrd(1)) - ycgrid(ixcgrd(3), iycgrd(3)));
        if (c4.kspher > 0) {
            const float clat = math::cos(c3.degrad * (ycgrid(ixcgrd(1), iycgrd(1)) + c2.yoffs));
            idx = idx / (clat * c4.lendeg);
            idy = idy / c4.lendeg;
        }

        // The number of directions in each quadrant, and the directions of
        // this sweep's quadrant.
        fortran::Fixed<int, 4> nid;
        int idcum = 0;
        for (int idir = 1; idir <= 4; ++idir) {
            nid(idir) = ((mdc * idir) / 4) - idcum;
            idcum = (mdc * idir) / 4;
        }
        int idmin = mdc + 1;
        int idmax = 0;
        int idir = 1;
        int ncurid = 0;
        for (int id = 1; id <= mdc; ++id) {
            if (idir == swpdir) {
                idmin = std::min(id, idmin);
                idmax = std::max(id, idmax);
            }
            ncurid = ncurid + 1;
            if (ncurid >= nid(idir)) {
                idir = idir + 1;
                ncurid = 0;
            }
        }

        fortran::do_concurrent(idmin, idmax, 1, msc, [&](int id, int is) {
            const float tcf1 = c3.numobs > 0 ? obredf(id, is, 1) : 1.F;
            const float tcf2 = c3.numobs > 0 ? obredf(id, is, 2) : 1.F;
            const float cden = (idx * cax(id, is, 1)) + (idy * cay(id, is, 1));
            const float cnum = (((idx * cax(id, is, 2)) * tcf1) * ac2(id, is, kcgrd(2))) +
                               (((idy * cay(id, is, 3)) * tcf2) * ac2(id, is, kcgrd(3)));
            if (c3.acupda) {
                ac2(id, is, kcgrd(1)) = cnum / cden;
            }
        });
    } else {
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                if (anybin(id, is)) {
                    // The weights of the two upwind points.
                    const float cden = (rdx(1) * cax(id, is, 1)) + (rdy(1) * cay(id, is, 1));
                    const float cnum =
                        ((rdx(1) + rdx(2)) * cax(id, is, 1)) + ((rdy(1) + rdy(2)) * cay(id, is, 1));
                    const float weig1 = cden / cnum;
                    const float weig2 = 1.F - weig1;

                    const float tcf1 = c3.numobs > 0 ? obredf(id, is, 1) : 1.F;
                    const float tcf2 = c3.numobs > 0 ? obredf(id, is, 2) : 1.F;
                    const float fac_a = (tcf1 * weig1) * ac2(id, is, kcgrd(2));
                    const float fac_b = (tcf2 * weig2) * ac2(id, is, kcgrd(3));
                    if (c3.acupda) {
                        // swancom5.f:4598: maxss, 0. the source.
                        ac2(id, is, kcgrd(1)) = fortran::maxss(fac_a + fac_b, 0.F);
                    }
                }
            }
        });
    }

    if (m.ocpcomm4.itest >= 140 && c4.testfl) {
        io.write(m.ocpcomm4.printf, "(' PREDT : POINT INDX  SWPDIR         :',2I5)")
            << kcgrd(1) << swpdir;
        for (int is = 1; is <= isstop; ++is) {
            for (int iddum = idcmin(is) - 1; iddum <= idcmax(is) + 1; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(m.ocpcomm4.printf,
                         "('       : IS ID AC2 AC2(2) AC2(3) ANYBIN   :', 2I5,3(E12.4),L4)")
                    << is << id << ac2(id, is, kcgrd(1)) << ac2(id, is, kcgrd(2))
                    << ac2(id, is, kcgrd(3)) << anybin(id, is);
            }
        }
    }
}

}  // namespace barracuda::swan
