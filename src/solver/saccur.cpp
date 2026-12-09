// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/saccur.hpp"

#include <array>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

void saccur(model::Modules& m, fortran::Io& io, const float* dep2_, const int* kgrpnt_,
            const int* xytst_, const float* ac2_, const float* spcsig_, float& accur,
            float* hsacc1_, float* hsacc2_, float* sacc1_, float* sacc2_, float* delhs_,
            float* deltm_, int i1myc, int i2myc) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SACCUR");
    }
    const auto& c3 = m.swcomm3;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const Convergence c{.hsacc1 = hsacc1_, .hsacc2 = hsacc2_, .sacc1 = sacc1_, .sacc2 = sacc2_};
    const CriterionRange r = criterion_range(m, i1myc, i2myc);

    // COMMON /SACCUR_MT_COM/ shares the sums between OpenMP threads, which the
    // reference build has none of, and SACCUR resets them on entry. Its
    // WETGRD also counts the wet points, but nothing reads it, so it is left
    // out.

    // Keep the last iteration's values.
    for (int ix = r.ix1; ix <= r.ix2; ++ix) {
        for (int iy = r.iy1; iy <= r.iy2; ++iy) {
            saccur_keep(c3, c, dep2_, kgrpnt(ix, iy));
        }
    }

    // This iteration's wave height and mean frequency.
    for (int ix = r.ix1; ix <= r.ix2; ++ix) {
        for (int iy = r.iy1; iy <= r.iy2; ++iy) {
            saccur_moments(c3, c, dep2_, spcsig_, ac2_, kgrpnt(ix, iy));
        }
    }

    // The mean wave height and frequency over the wet points.
    const SaccurSums means = saccur_means(m, io, saccur_sums(c3, c, dep2_, kgrpnt_, r));

    // Count the converged points.
    int iaccurt = 0;
    {
        model::SweepScope scope(m);
        SaccurChanges changes;
        for (int ix = r.ix1; ix <= r.ix2; ++ix) {
            for (int iy = r.iy1; iy <= r.iy2; ++iy) {
                if (saccur_converged(scope.sweep, io, c, dep2_, delhs_, deltm_, xytst_, ix, iy,
                                     kgrpnt(ix, iy), means, changes)) {
                    iaccurt = iaccurt + 1;
                }
            }
        }
    }

    accur = saccur_accuracy(m, io, iaccurt, means.nindx);
}

BARRACUDA_HD void saccur_keep(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                              int indx) {
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc1(c.hsacc1, {mcgrd});
    const fortran::ArrayView<float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<float, 1> sacc1(c.sacc1, {mcgrd});
    const fortran::ArrayView<float, 1> sacc2(c.sacc2, {mcgrd});
    if (dep2(indx) > c3.depmin) {
        // swancom1.f:4683 and 4684: maxss, 1.E-20 the source.
        hsacc1(indx) = fortran::maxss(hsacc2(indx), 1.E-20F);
        sacc1(indx) = fortran::maxss(sacc2(indx), 1.E-20F);
    } else {
        hsacc1(indx) = 0.F;
        sacc1(indx) = 0.F;
    }
}

BARRACUDA_HD void saccur_moments(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                                 const float* spcsig_, const float* ac2_, int indx) {
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, mcgrd});
    const fortran::ArrayView<float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<float, 1> sacc2(c.sacc2, {mcgrd});
    if (dep2(indx) > c3.depmin) {
        float sme_t = 0.F;
        float sme_b = 0.F;
        for (int is = 1; is <= c3.msc; ++is) {
            for (int id = 1; id <= c3.mdc; ++id) {
                const float acs2 = (spcsig(is) * spcsig(is)) * ac2(id, is, indx);
                const float acs3 = spcsig(is) * acs2;
                sme_b = sme_b + acs2;
                sme_t = sme_t + acs3;
            }
        }
        sme_b = (sme_b * c3.frintf) * c3.ddir;
        sme_t = (sme_t * c3.frintf) * c3.ddir;
        if (sme_b <= 0.F) {
            // The reference also sets SME_B to 1E-20 here, which nothing
            // reads.
            sacc2(indx) = 1.E-20F;
            hsacc2(indx) = 1.E-20F;
        } else {
            // swancom1.f:4736 and 4737: maxss, 1.E-20 the source.
            sacc2(indx) = fortran::maxss(sme_t / sme_b, 1.E-20F);
            hsacc2(indx) = fortran::maxss(4.F * math::sqrt(sme_b), 1.E-20F);
        }
    }
}

BARRACUDA_HD SaccurSums saccur_sums(const model::Swcomm3& c3, const Convergence& c,
                                    const float* dep2_, const int* kgrpnt_,
                                    const CriterionRange& r) {
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<const float, 1> sacc2(c.sacc2, {mcgrd});
    SaccurSums sums;
    for (int ix = r.ix1; ix <= r.ix2; ++ix) {
        for (int iy = r.iy1; iy <= r.iy2; ++iy) {
            const int indx = kgrpnt(ix, iy);
            if (dep2(indx) > c3.depmin) {
                sums.hsmn2 = sums.hsmn2 + hsacc2(indx);
                sums.smn2 = sums.smn2 + sacc2(indx);
                sums.nindx = sums.nindx + 1;
            }
        }
    }
    return sums;
}

SaccurSums saccur_means(model::Modules& m, fortran::Io& io, const SaccurSums& sums) {
    const auto& par = m.m_parall;
    float hsmn2 = 0.F;
    float smn2 = 0.F;
    int nindx = 0;
    nindx = nindx + sums.nindx;
    hsmn2 = hsmn2 + sums.hsmn2;
    smn2 = smn2 + sums.smn2;
    std::array<float, 2> arr = {hsmn2, smn2};
    swreduce(m, io, arr.data(), 2, par.swreal, par.swsum);
    swreduce(m, io, &nindx, 1, par.swint, par.swsum);
    return {.hsmn2 = arr[0] / static_cast<float>(nindx),
            .smn2 = arr[1] / static_cast<float>(nindx),
            .nindx = nindx};
}

BARRACUDA_HD bool saccur_converged(model::Sweep& m, fortran::Io& io, const Convergence& c,
                                   const float* dep2_, float* delhs_, float* deltm_,
                                   const int* xytst_, int ix, int iy, int indx,
                                   const SaccurSums& means, SaccurChanges& changes) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int mcgrd = c3.mcgrd;
    const int nptst = m.swcomm4.nptst;
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {2 * fortran::Index{nptst}});
    const fortran::ArrayView<const float, 1> hsacc1(c.hsacc1, {mcgrd});
    const fortran::ArrayView<const float, 1> hsacc2(c.hsacc2, {mcgrd});
    const fortran::ArrayView<const float, 1> sacc1(c.sacc1, {mcgrd});
    const fortran::ArrayView<const float, 1> sacc2(c.sacc2, {mcgrd});
    const fortran::ArrayView<float, 1> delhs(delhs_, {mcgrd});
    const fortran::ArrayView<float, 1> deltm(deltm_, {mcgrd});
    const float hsmn2 = means.hsmn2;
    const float smn2 = means.smn2;
    float& tmrel = changes.tmrel;
    float& tmabs = changes.tmabs;
    float& tmoval = changes.tmoval;
    float& hsrel = changes.hsrel;
    float& hsabs = changes.hsabs;
    float& hsoval = changes.hsoval;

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
    bool converged = false;
    if (dep2(indx) > c3.depmin) {
        tmrel = std::abs(sacc2(indx) - sacc1(indx)) / sacc1(indx);
        tmabs = std::abs((c3.pi2 / sacc2(indx)) - (c3.pi2 / sacc1(indx)));
        tmoval = std::abs(sacc2(indx) - sacc1(indx)) / smn2;
        hsrel = std::abs(hsacc2(indx) - hsacc1(indx)) / hsacc1(indx);
        hsabs = std::abs(hsacc2(indx) - hsacc1(indx));
        hsoval = std::abs(hsacc2(indx) - hsacc1(indx)) / hsmn2;
        // The reference evaluates the second EQREAL only when the first is
        // false.
        if (eqreal(m, io, sacc1(indx), 1.E-20F) || eqreal(m, io, sacc2(indx), 1.E-20F)) {
            deltm(indx) = 0.F;
        } else {
            deltm(indx) = tmabs;
        }
        delhs(indx) = hsabs;
        if (itest >= 30 && testfl) {
            io.write(printf, "(' SACCUR: SA2 SA1 HSA2 HSA1       :',4E12.4)")
                << sacc2(indx) << sacc1(indx) << hsacc2(indx) << hsacc1(indx);
            io.write(printf, "(' SACCUR: TMREL HSREL TMABS HSABS :',4E12.4)")
                << tmrel << hsrel << tmabs << hsabs;
        }
        if ((tmrel <= c3.pnums(1) || tmoval <= c3.pnums(16)) &&
            (hsrel <= c3.pnums(1) || hsoval <= c3.pnums(15))) {
            converged = true;
        }
        if (tstfl) {
            if (changes.lhead) {
                io.write(printf,
                         "(25X,'dHrel          ','dHoval         ',"
                         "'dTm01rel       ','dTm01oval ')");
            }
            io.write(printf,
                     "(1X,SS,'(IX,IY)=(',I5,',',I5,')','  ',"
                     "1PE13.6E2,'  ',1PE13.6E2,'  ',1PE13.6E2,'  ',"
                     "1PE13.6E2)")
                << (ix + par.mxf) - 2 << (iy + par.myf) - 2 << hsrel << hsoval << tmrel << tmoval;
            changes.lhead = false;
        }
    } else {
        deltm(indx) = 0.0F;
        delhs(indx) = 0.0F;
    }
    if (itest >= 30 && testfl) {
        io.write(printf, "(' SACCUR: TMREL, TMABS, TMOVAL  :',3E12.4)") << tmrel << tmabs << tmoval;
        io.write(printf, "(' SACCUR: HSREL, HSABS, HSOVAL  :',3E12.4)") << hsrel << hsabs << hsoval;
    }
    return converged;
}

#if defined(__CUDACC__)
BARRACUDA_HD void saccur_occurrences_moments(const model::Swcomm3& c3, const Convergence& c,
                                             const float* dep2_, const float* spcsig_,
                                             const float* ac2_, int indx, int occurrences) {
    if (occurrences != 0) {
        saccur_keep(c3, c, dep2_, indx);
        saccur_moments(c3, c, dep2_, spcsig_, ac2_, indx);
    }
}

BARRACUDA_HD int saccur_occurrences_converged(model::Sweep& m, fortran::Io& io,
                                              const Convergence& c, const float* dep2_,
                                              float* delhs_, float* deltm_, const int* xytst_,
                                              int indx, const SaccurSums& means, int occurrences) {
    if (occurrences == 0) {
        return 0;
    }
    SaccurChanges changes;
    return saccur_converged(m, io, c, dep2_, delhs_, deltm_, xytst_, 0, 0, indx, means, changes)
               ? occurrences
               : 0;
}
#endif

float saccur_accuracy(model::Modules& m, fortran::Io& io, int iaccur, int nindx) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int printf = m.ocpcomm4.printf;
    int total = 0;
    total = total + iaccur;
    swreduce(m, io, &total, 1, par.swint, par.swsum);
    const float accur = (static_cast<float>(total) * 100.F) / static_cast<float>(nindx);
    if (m.ocpcomm4.itest >= 30) {
        io.write(printf, "(' SACCUR: PNUMS(1) DHABS DTABS  :',3E12.4)")
            << c3.pnums(1) << c3.pnums(2) << c3.pnums(3);
        io.write(printf, "(' SACCUR: WETGRD IACCUR ACCUR   :',2I8,E12.4)")
            << nindx << total << accur;
    }
    return accur;
}

}  // namespace barracuda::swan
