// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanConvAccur.ftn90.

#include "solver/swanconvaccur.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

void swanconvaccur(model::Modules& m, fortran::Io& io, float& accur, float* hscurr_, float* tmcurr_,
                   float* delhs_, float* deltm_, const int* xytst_, const float* spcsig_,
                   const float* ac2_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanConvAccur");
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
    const fortran::ArrayView<float, 1> tmcurr(tmcurr_, {nverts});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const auto& vert = m.swangridobjects.gridobject.vert_grid;

    // COMMON /CONVACCUR/ shares these between OpenMP threads, which the
    // reference build has none of, and SwanConvAccur zeroes them on entry
    // (HSMEAN and TMMEAN twice).
    float npacc = 0.F;
    float nwetp = 0.F;
    float hsmean = 0.F;
    float tmmean = 0.F;

    for (int ivert = 1; ivert <= nverts; ++ivert) {
        deltm(ivert) = 0.F;
    }
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        delhs(ivert) = 0.F;
    }

    bool lhead = true;

    // the mean wave height and mean period of the last iteration over the
    // active vertices
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        if (vert(ivert).active) {
            nwetp = nwetp + 1.F;
            hsmean = hsmean + hscurr(ivert);
            tmmean = tmmean + tmcurr(ivert);
        }
    }

    // the sums over the subdomains of a parallel run
    swreduce(m, io, &nwetp, 1, par.swreal, par.swsum);
    swreduce(m, io, &hsmean, 1, par.swreal, par.swsum);
    swreduce(m, io, &tmmean, 1, par.swreal, par.swsum);

    hsmean = hsmean / nwetp;
    tmmean = tmmean / nwetp;

    // the relative and overall changes of wave height and mean period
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

            // the last iteration's wave height and mean period
            // SwanConvAccur.f90:167 and 168: maxss, 1.e-20 the source.
            const float hsprev = fortran::maxss(hscurr(ivert), 1.E-20F);
            const float tmprev = fortran::maxss(tmcurr(ivert), 1.E-20F);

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
                // SwanConvAccur.f90:185: maxss, 1.e-20 the source.
                hscurr(ivert) = fortran::maxss(4.F * math::sqrt(m0), 1.E-20F);
            } else {
                hscurr(ivert) = 1.E-20F;
            }
            if (m1 > 0.F) {
                // SwanConvAccur.f90:190: maxss, 1.e-20 the source.
                tmcurr(ivert) = fortran::maxss(c3.pi2 * (m0 / m1), 1.E-20F);
            } else {
                tmcurr(ivert) = 1.E-20F;
            }

            // the changes since the last iteration
            const float hsabs = std::abs(hscurr(ivert) - hsprev);
            const float tmabs = std::abs(tmcurr(ivert) - tmprev);

            delhs(ivert) = hsabs;
            deltm(ivert) = tmabs;

            // the accuracies required of them
            const float hsrel = c3.pnums(1) * hsprev;
            const float hsoval = c3.pnums(15) * hsmean;

            const float tmrel = c3.pnums(1) * tmprev;
            const float tmoval = c3.pnums(16) * tmmean;

            // SwanConvAccur.f90:213: maxss, hsrel the source, then maxss,
            // tmrel the source.
            if (hsabs <= fortran::maxss(hsoval, hsrel) && tmabs <= fortran::maxss(tmoval, tmrel)) {
                npacc = npacc + 1.F;
            }

            if (tstfl) {
                if (lhead) {
                    io.write(printf,
                             "(13x,'dHrel          ','dHoval         ','dTm01rel       ',"
                             "'dTm01oval ')");
                }
                io.write(printf,
                         "(1x,ss,'k=',i7,'  ',1pe13.6e2,'  ',1pe13.6e2,'  ',1pe13.6e2,'  ',"
                         "1pe13.6e2)")
                    << ivert << hsabs / hsprev << hsabs / hsmean << tmabs / tmprev
                    << tmabs / tmmean;
                lhead = false;
            }
        } else {
            hscurr(ivert) = 1.E-20F;
            tmcurr(ivert) = 1.E-20F;
        }
    }

    // the sum over the subdomains of a parallel run
    swreduce(m, io, &npacc, 1, par.swreal, par.swsum);

    // the percentage of active vertices that have converged
    if (nwetp > 0.F) {
        accur = static_cast<float>(fortran::ceiling((npacc * 10000.F) / nwetp)) / 100.F;
    }
}

}  // namespace barracuda::swan
