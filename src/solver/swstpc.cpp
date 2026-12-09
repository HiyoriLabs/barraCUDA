// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/swstpc.hpp"

#include <array>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

void swstpc(model::Modules& m, fortran::Io& io, float* hsacc0_, float* hsacc1_, float* hsacc2_,
            float* sacc0_, float* sacc1_, float* sacc2_, float* hsdifc_, float* tmdifc_,
            float* delhs_, float* deltm_, const float* dep2_, float& accur, int i1myc, int i2myc) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSTPC");
    }
    const auto& c3 = m.swcomm3;
    const auto& g = m.m_genarr;
    const Convergence c{.hsacc0 = hsacc0_,
                        .hsacc1 = hsacc1_,
                        .hsacc2 = hsacc2_,
                        .sacc0 = sacc0_,
                        .sacc1 = sacc1_,
                        .sacc2 = sacc2_,
                        .hsdifc = hsdifc_,
                        .tmdifc = tmdifc_};
    const CriterionRange r = criterion_range(m, i1myc, i2myc);

    int wetgrdt = 0;
    for (int ix = r.ix1; ix <= r.ix2; ++ix) {
        for (int iy = r.iy1; iy <= r.iy2; ++iy) {
            if (swstpc_keep(c3, c, dep2_, g.kgrpnt(ix, iy))) {
                wetgrdt = wetgrdt + 1;
            }
        }
    }

    for (int ix = r.ix1; ix <= r.ix2; ++ix) {
        for (int iy = r.iy1; iy <= r.iy2; ++iy) {
            wetgrdt = wetgrdt +
                      swstpc_moments(c3, c, dep2_, g.spcsig.data(), g.ac2.data(), g.kgrpnt(ix, iy));
        }
    }

    int iaccurt = 0;
    {
        model::SweepScope scope(m);
        bool lhead = true;
        for (int ix = r.ix1; ix <= r.ix2; ++ix) {
            for (int iy = r.iy1; iy <= r.iy2; ++iy) {
                if (swstpc_converged(scope.sweep, io, c, dep2_, delhs_, deltm_, g.xytst.data(), ix,
                                     iy, g.kgrpnt(ix, iy), lhead)) {
                    iaccurt = iaccurt + 1;
                }
            }
        }
    }

    accur = swstpc_accuracy(m, io, iaccurt, wetgrdt);
}

BARRACUDA_HD bool swstpc_keep(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                              int indx) {
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc0(c.hsacc0, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc1(c.hsacc1, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<float, 1> sacc0(c.sacc0, {mcgrd});
    const fortran::ArrayView<float, 1> sacc1(c.sacc1, {mcgrd});
    const fortran::ArrayView<float, 1> sacc2(c.sacc2, {mcgrd});
    if (dep2(indx) > c3.depmin) {
        hsacc0(indx) = fortran::maxss(hsacc1(indx), 1.E-20F);
        hsacc1(indx) = fortran::maxss(hsacc2(indx), 1.E-20F);
        sacc0(indx) = fortran::maxss(sacc1(indx), 1.E-20F);
        sacc1(indx) = fortran::maxss(sacc2(indx), 1.E-20F);
        return true;
    }
    hsacc0(indx) = 0.F;
    hsacc1(indx) = 0.F;
    sacc0(indx) = 0.F;
    sacc1(indx) = 0.F;
    return false;
}

BARRACUDA_HD int swstpc_moments(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                                const float* spcsig_, const float* ac2_, int indx) {
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, mcgrd});
    const fortran::ArrayView<float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<float, 1> sacc2(c.sacc2, {mcgrd});
    if (dep2(indx) > c3.depmin) {
        float xmom0 = 0.F;
        float xmom1 = 0.F;
        for (int is = 1; is <= c3.msc; ++is) {
            for (int id = 1; id <= c3.mdc; ++id) {
                const float acs2 = (spcsig(is) * spcsig(is)) * ac2(id, is, indx);
                const float acs3 = spcsig(is) * acs2;
                xmom0 = xmom0 + acs2;
                xmom1 = xmom1 + acs3;
            }
        }
        xmom0 = (xmom0 * c3.frintf) * c3.ddir;
        xmom1 = (xmom1 * c3.frintf) * c3.ddir;
        if (xmom0 > 0.F) {
            hsacc2(indx) = fortran::maxss(4.F * math::sqrt(xmom0), 1.E-20F);
            sacc2(indx) = fortran::maxss(xmom1 / xmom0, 1.E-20F);
        } else if (c3.iqcm != 0 && xmom0 < 0.F) {
            hsacc2(indx) = -1.F;
            return -1;
        } else {
            hsacc2(indx) = 1.E-20F;
            sacc2(indx) = 1.E-20F;
        }
    }
    return 0;
}

BARRACUDA_HD bool swstpc_converged(model::Sweep& m, fortran::Io& io, const Convergence& c,
                                   const float* dep2_, float* delhs_, float* deltm_,
                                   const int* xytst_, int ix, int iy, int indx, bool& lhead) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int mcgrd = c3.mcgrd;
    const int nptst = m.swcomm4.nptst;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {fortran::Index{2} * nptst});
    const fortran::ArrayView<float, 1> hsacc0(c.hsacc0, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc1(c.hsacc1, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<float, 1> sacc0(c.sacc0, {mcgrd});
    const fortran::ArrayView<float, 1> sacc1(c.sacc1, {mcgrd});
    const fortran::ArrayView<float, 1> sacc2(c.sacc2, {mcgrd});
    const fortran::ArrayView<float, 1> hsdifc(c.hsdifc, {mcgrd});
    const fortran::ArrayView<float, 1> tmdifc(c.tmdifc, {mcgrd});
    const fortran::ArrayView<float, 1> delhs(delhs_, {mcgrd});
    const fortran::ArrayView<float, 1> deltm(deltm_, {mcgrd});

    bool tstfl = false;
    if (nptst > 0) {
        for (int ii = 1; ii <= nptst; ++ii) {
            if (ix != xytst((2 * ii) - 1)) {
                continue;
            }
            if (iy != xytst(2 * ii)) {
                continue;
            }
            tstfl = true;
        }
    }
    delhs(indx) = 0.F;
    deltm(indx) = 0.F;
    bool lconv = false;
    if (dep2(indx) > c3.depmin) {
        const float hsabs = std::abs(hsacc2(indx) - hsacc1(indx));
        const float hsrel = hsabs / hsacc2(indx);
        const float tmabs = std::abs((c3.pi2 / sacc2(indx)) - (c3.pi2 / sacc1(indx)));
        const float tmrel = tmabs / sacc2(indx);
        const float hsdifo = hsdifc(indx);
        hsdifc(indx) = 0.5F * (hsacc2(indx) - hsacc0(indx));
        const float hscurv = std::abs(hsdifc(indx) - hsdifo) / hsacc2(indx);
        const float tmdifo = tmdifc(indx);
        tmdifc(indx) = 0.5F * (sacc2(indx) - sacc0(indx));
        const float tmcurv = std::abs(tmdifc(indx) - tmdifo) / sacc2(indx);
        delhs(indx) = hsabs;
        if (eqreal(m, io, sacc1(indx), 1.E-20F) || eqreal(m, io, sacc2(indx), 1.E-20F)) {
            deltm(indx) = 0.F;
        } else {
            deltm(indx) = tmabs;
        }
        if (c3.iqcm == 0) {
            lconv = (hsabs <= c3.pnums(2) || (hsrel <= c3.pnums(1) && hscurv <= c3.pnums(15))) &&
                    (tmcurv <= c3.pnums(16) && (tmrel <= c3.pnums(1) || tmabs <= c3.pnums(3)));
        } else {
            if (hsacc1(indx) != 1.E-20F && hsacc2(indx) != -1.F) {
                lconv = hsrel <= c3.pnums(1) || hsabs <= c3.pnums(2);
            } else {
                lconv = false;
            }
        }
        if (tstfl && c3.iqcm == 0) {
            if (lhead) {
                io.write(printf,
                         "(25X,'dHabs          ','dHrel          ',"
                         "'Curvature H    ',"
                         "'dTabs          ','dTrel          ',"
                         "'Curvature T    ')");
            }
            io.write(printf,
                     "(1X,SS,'(IX,IY)=(',I5,',',I5,')','  ',"
                     "1PE13.6E2,'  ',1PE13.6E2,'  ',1PE13.6E2,'  ',"
                     "1PE13.6E2,'  ',1PE13.6E2,'  ',1PE13.6E2)")
                << (ix + par.mxf) - 2 << (iy + par.myf) - 2 << hsabs << hsrel << hscurv << tmabs
                << tmrel << tmcurv;
            lhead = false;
        }
    }
    return lconv;
}

#if defined(__CUDACC__)
BARRACUDA_HD Occurrences swstpc_occurrences(model::Sweep& m, fortran::Io& io, const Convergence& c,
                                            const float* dep2_, const float* spcsig_,
                                            const float* ac2_, float* delhs_, float* deltm_,
                                            const int* xytst_, int indx, int occurrences) {
    Occurrences counts;
    if (occurrences == 0) {
        return counts;
    }
    const auto& c3 = m.swcomm3;
    const int repeats = occurrences < 2 ? occurrences : 2;
    int wet = 0;
    for (int k = 1; k <= repeats; ++k) {
        wet = swstpc_keep(c3, c, dep2_, indx) ? 1 : 0;
    }
    wet += swstpc_moments(c3, c, dep2_, spcsig_, ac2_, indx);
    counts.wet = occurrences * wet;
    bool lhead = true;
    for (int k = 1; k <= repeats; ++k) {
        if (swstpc_converged(m, io, c, dep2_, delhs_, deltm_, xytst_, 0, 0, indx, lhead)) {
            counts.converged += k == 1 ? 1 : occurrences - 1;
        }
    }
    return counts;
}
#endif

float swstpc_accuracy(model::Modules& m, fortran::Io& io, int iaccur, int wetgrd) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int printf = m.ocpcomm4.printf;
    std::array<int, 2> iarr = {iaccur, wetgrd};
    swreduce(m, io, iarr.data(), 2, par.swint, par.swsum);
    iaccur = iarr[0];
    wetgrd = iarr[1];
    const float accur = static_cast<float>(fortran::ceiling((static_cast<float>(iaccur) * 10000.F) /
                                                            static_cast<float>(wetgrd))) /
                        100.F;
    if (m.ocpcomm4.itest >= 30) {
        io.write(printf, "(' SWSTPC: DHREL DHABS CURV      :',3E12.4)")
            << c3.pnums(1) << c3.pnums(2) << c3.pnums(15);
        io.write(printf, "(' SWSTPC: WETGRD IACCUR ACCUR   :',2I8,E12.4)")
            << wetgrd << iaccur << accur;
    }
    return accur;
}

}  // namespace barracuda::swan
