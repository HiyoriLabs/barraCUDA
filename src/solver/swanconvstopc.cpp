// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanConvStopc.ftn90.

#include "solver/swanconvstopc.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

void swanconvstopc(model::Modules& m, fortran::Io& io, float& accur, float* hscurr_, float* hsprev_,
                   float* hsdifc_, float* tmcurr_, float* tmprev_, float* tmdifc_, float* delhs_,
                   float* deltm_, const int* xytst_, const float* spcsig_, const float* ac2_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanConvStopc");
    }
    const model::Swcomm3& c3 = m.swcomm3;
    const model::MParall& par = m.m_parall;
    const int nverts = m.swangriddata.nverts;
    const int nptst = m.swcomm4.nptst;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<const int, 1> xytst(xytst_, {nptst});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, nverts});
    const fortran::ArrayView<float, 1> delhs(delhs_, {nverts});
    const fortran::ArrayView<float, 1> deltm(deltm_, {nverts});
    const fortran::ArrayView<float, 1> hscurr(hscurr_, {nverts});
    const fortran::ArrayView<float, 1> hsdifc(hsdifc_, {nverts});
    const fortran::ArrayView<float, 1> hsprev(hsprev_, {nverts});
    const fortran::ArrayView<float, 1> tmcurr(tmcurr_, {nverts});
    const fortran::ArrayView<float, 1> tmdifc(tmdifc_, {nverts});
    const fortran::ArrayView<float, 1> tmprev(tmprev_, {nverts});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const auto& vert = m.swangridobjects.gridobject.vert_grid;

    // COMMON /CONVSTOPC/ shares these between OpenMP threads, which the
    // reference build has none of, and SwanConvStopc zeroes them on entry.
    float npacc = 0.F;
    float nwetp = 0.F;

    for (int ivert = 1; ivert <= nverts; ++ivert) {
        deltm(ivert) = 0.F;
    }
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        delhs(ivert) = 0.F;
    }

    bool lhead = true;

    // the changes and curvatures of wave height and mean period
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        if (vert(ivert).active) {
            // whether the vertex is a test point
            bool tstfl = false;
            if (nptst > 0) {
                for (int j = 1; j <= nptst; ++j) {
                    if (ivert != xytst(j)) {
                        continue;
                    }
                    tstfl = true;
                }
            }

            // the active vertices
            nwetp = nwetp + 1.F;

            // the wave height and mean period of the last two iterations
            // SwanConvStopc.f90:159 to 162: maxss, 1.e-20 the source.
            const float hsprev0 = fortran::maxss(hsprev(ivert), 1.E-20F);
            hsprev(ivert) = fortran::maxss(hscurr(ivert), 1.E-20F);
            const float tmprev0 = fortran::maxss(tmprev(ivert), 1.E-20F);
            tmprev(ivert) = fortran::maxss(tmcurr(ivert), 1.E-20F);

            // this iteration's
            float m0 = 0.F;
            float m1 = 0.F;
            for (int is = 1; is <= c3.msc; ++is) {
                for (int id = 1; id <= c3.mdc; ++id) {
                    const float fact = (spcsig(is) * spcsig(is)) * ac2(id, is, ivert);
                    m0 = m0 + fact;
                    m1 = m1 + (fact * spcsig(is));
                }
            }
            m0 = (m0 * c3.frintf) * c3.ddir;
            m1 = (m1 * c3.frintf) * c3.ddir;

            if (m0 > 0.F) {
                // SwanConvStopc.f90:179: maxss, 1.e-20 the source.
                hscurr(ivert) = fortran::maxss(4.F * math::sqrt(m0), 1.E-20F);
            } else if (c3.iqcm != 0 && m0 < 0.F) {
                hscurr(ivert) = -1.F;
                nwetp = nwetp - 1.F;
            } else {
                hscurr(ivert) = 1.E-20F;
            }
            if (m1 > 0.F) {
                // SwanConvStopc.f90:187: maxss, 1.e-20 the source.
                tmcurr(ivert) = fortran::maxss(c3.pi2 * (m0 / m1), 1.E-20F);
            } else {
                tmcurr(ivert) = 1.E-20F;
            }

            // the changes since the last iteration
            const float hsabs = std::abs(hscurr(ivert) - hsprev(ivert));
            const float tmabs = std::abs(tmcurr(ivert) - tmprev(ivert));

            delhs(ivert) = hsabs;
            deltm(ivert) = tmabs;

            // the curvature of the wave height's iteration curve
            const float hsdif0 = hsdifc(ivert);
            hsdifc(ivert) = 0.5F * (hscurr(ivert) - hsprev0);
            const float hscurv = std::abs(hsdifc(ivert) - hsdif0);

            // and of the mean period's
            const float tmdif0 = tmdifc(ivert);
            tmdifc(ivert) = 0.5F * (tmcurr(ivert) - tmprev0);
            const float tmcurv = std::abs(tmdifc(ivert) - tmdif0);

            // the accuracies required of the wave height
            const float hsrel = c3.pnums(1) * hscurr(ivert);
            const float curvah = c3.pnums(15) * hscurr(ivert);

            // and of the mean period
            const float tmrel = c3.pnums(1) * tmcurr(ivert);
            const float curvat = c3.pnums(16) * tmcurr(ivert);

            bool lconv = false;
            if (c3.iqcm == 0) {
                // SwanConvStopc.f90:225: maxss, tmrel the source.
                lconv = (hsabs <= c3.pnums(2) || (hsabs <= hsrel && hscurv <= curvah)) &&
                        (tmcurv <= curvat && tmabs <= fortran::maxss(c3.pnums(3), tmrel));
            } else {
                if (hscurr(ivert) != -1.F && hsprev(ivert) != 1.E-20F) {
                    // SwanConvStopc.f90:231: maxss, PNUMS(2) the source.
                    lconv = hsabs <= fortran::maxss(hsrel, c3.pnums(2));
                } else {
                    lconv = false;
                }
            }

            // the vertices that have converged
            if (lconv) {
                npacc = npacc + 1.F;
            }

            if (tstfl && c3.iqcm == 0) {
                if (lhead) {
                    io.write(printf,
                             "(13x,'dHabs          ','dHrel          ','Curvature H    ',"
                             "'dTabs          ','dTrel          ','Curvature T    ')");
                }
                io.write(printf,
                         "(1x,ss,'k=',i7,'  ',1pe13.6e2,'  ',1pe13.6e2,'  ',1pe13.6e2,'  ',"
                         "1pe13.6e2,'  ',1pe13.6e2,'  ',1pe13.6e2)")
                    << ivert << hsabs << hsabs / hscurr(ivert) << hscurv / hscurr(ivert) << tmabs
                    << tmabs / tmcurr(ivert) << tmcurv / tmcurr(ivert);
                lhead = false;
            }
        } else {
            hscurr(ivert) = 1.E-20F;
            tmcurr(ivert) = 1.E-20F;
        }
    }

    // the sums over the subdomains of a parallel run
    swreduce(m, io, &nwetp, 1, par.swreal, par.swsum);
    swreduce(m, io, &npacc, 1, par.swreal, par.swsum);

    // the percentage of active vertices that have converged
    if (nwetp > 0.F) {
        accur = static_cast<float>(fortran::ceiling((npacc * 10000.F) / nwetp)) / 100.F;
    }
}

}  // namespace barracuda::swan
