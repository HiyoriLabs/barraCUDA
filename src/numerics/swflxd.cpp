// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/swflxd.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

// The reference folds each FACT = MIN(2., F) into the limiter after it,
// MAX(0., MIN(2.*R,FACT)), and computes MAX(0., MIN(MIN(2.*R, 2.), F)) with
// minss and maxss in the orders noted at each, which differ for a NaN ratio R
// or a NaN F.
namespace {

// SWFLXD for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swflxd_body(M& m, fortran::Io& io, const float* cad_, float* imatla_,
                              float* imatda_, float* imatua_, float* imatra_, const float* ac2_,
                              float dd, const bool* anybin_, float* leakc1_, const int* idcmin_,
                              const int* idcmax_, int isstop) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWFLXD");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const bool fulcir = c3.fulcir;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 3> cad(cad_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> leakc1(leakc1_, {mdc, msc});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const int ind1 = c3.kcgrd(1);

    const float ddi = 1.F / dd;
    const float xkap = c3.pnums(6);
    // Each frequency's bins are updated by its own iteration of a DO
    // CONCURRENT, the directions in SWAN's order, as a face updates the bins
    // on both sides of it.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (!anybin(id, is)) {
                continue;
            }
            if (iddum == idcmin(is)) {
                // The lower face of the first direction, with the neighbour
                // IDM below it; none (IDM 0) at the lower edge of a sector.
                int idm = 0;
                float cadm = 0.F;
                bool binm = false;
                float acm = 0.F;
                if (fulcir || id > 1) {
                    idm = fortran::mod(iddum - 2 + mdc, mdc) + 1;
                    cadm = cad(idm, is, 1);
                    binm = anybin(idm, is);
                    if (!binm) {
                        acm = ac2(idm, is, ind1);
                    }
                } else {
                    idm = 0;
                    cadm = cad(id, is, 1);
                    binm = false;
                    acm = 0.F;
                }
                const float cav = 0.5F * (cad(id, is, 1) + cadm);
                const float cap = 0.5F * (cav + std::abs(cav));
                const float can = 0.5F * (cav - std::abs(cav));
                float act0 = 0.F;
                if (fulcir || id > 1) {
                    act0 = ac2(fortran::mod(iddum - 2 + mdc, mdc) + 1, is, ind1);
                } else {
                    act0 = 0.F;
                }
                float act1 = 0.F;
                if (fulcir || id > 2) {
                    act1 = ac2(fortran::mod(iddum - 3 + mdc, mdc) + 1, is, ind1);
                } else {
                    act1 = 0.F;
                }
                const float act2 = ac2(id, is, ind1);
                float act3 = 0.F;
                if (fulcir || id < mdc) {
                    act3 = ac2(fortran::mod(iddum + mdc, mdc) + 1, is, ind1);
                } else {
                    act3 = 0.F;
                }
                const float rap = ((act2 - act0) + 1.E-12F) / ((act0 - act1) + 1.E-12F);
                const float ran = ((act2 - act0) + 1.E-12F) / ((act3 - act2) + 1.E-12F);
                // swancom5.f:5355 to 5359: minss, 2. the source, then minss, F the
                // source, then maxss, 0. the source.
                const float factp = ((0.5F * (1.F + xkap)) * rap) + (0.5F * (1.F - xkap));
                const float xlimp =
                    fortran::maxss(fortran::minss(fortran::minss(2.F * rap, 2.F), factp), 0.F);
                const float factn = ((0.5F * (1.F + xkap)) * ran) + (0.5F * (1.F - xkap));
                const float xlimn =
                    fortran::maxss(fortran::minss(fortran::minss(2.F * ran, 2.F), factn), 0.F);
                const float dfcor =
                    0.5F * (((cap * xlimp) * (act0 - act1)) - ((can * xlimn) * (act3 - act2)));
                if (!binm) {
                    imatda(id, is) = imatda(id, is) - (ddi * can);
                    imatra(id, is) = imatra(id, is) + ((ddi * cap) * acm);
                    if (idm != 0) {
                        imatra(id, is) = imatra(id, is) + (ddi * dfcor);
                    }
                }
                if (idm == 0) {
                    if constexpr (model::kRecordAdddis) {
                        leakc1(id, is) = -can;
                    }
                }
            }

            // The upper face, with the neighbour IDP above it; none (IDP 0)
            // at the upper edge of a sector.
            int idp = 0;
            float cadp = 0.F;
            bool binp = false;
            float acp = 0.F;
            if (fulcir || id < mdc) {
                idp = fortran::mod(iddum + mdc, mdc) + 1;
                cadp = cad(idp, is, 1);
                binp = anybin(idp, is);
                if (!binp) {
                    acp = ac2(idp, is, ind1);
                }
            } else {
                idp = 0;
                cadp = cad(id, is, 1);
                binp = false;
                acp = 0.F;
            }
            const float cav = 0.5F * (cad(id, is, 1) + cadp);
            const float cap = 0.5F * (cav + std::abs(cav));
            const float can = 0.5F * (cav - std::abs(cav));
            const float act0 = ac2(id, is, ind1);
            float act1 = 0.F;
            if (fulcir || id > 1) {
                act1 = ac2(fortran::mod(iddum - 2 + mdc, mdc) + 1, is, ind1);
            } else {
                act1 = 0.F;
            }
            float act2 = 0.F;
            if (fulcir || id < mdc) {
                act2 = ac2(fortran::mod(iddum + mdc, mdc) + 1, is, ind1);
            } else {
                act2 = 0.F;
            }
            float act3 = 0.F;
            if (fulcir || id < mdc - 1) {
                act3 = ac2(fortran::mod(iddum + 1 + mdc, mdc) + 1, is, ind1);
            } else {
                act3 = 0.F;
            }
            const float rap = ((act2 - act0) + 1.E-12F) / ((act0 - act1) + 1.E-12F);
            const float ran = ((act2 - act0) + 1.E-12F) / ((act3 - act2) + 1.E-12F);
            // swancom5.f:5411 and 5412: minss, 2. the source, then minss with F the
            // destination, then maxss, 0. the source.
            const float factp = ((0.5F * (1.F + xkap)) * rap) + (0.5F * (1.F - xkap));
            const float xlimp =
                fortran::maxss(fortran::minss(factp, fortran::minss(2.F * rap, 2.F)), 0.F);
            // swancom5.f:5414 and 5415: as at 5358 and 5359.
            const float factn = ((0.5F * (1.F + xkap)) * ran) + (0.5F * (1.F - xkap));
            const float xlimn =
                fortran::maxss(fortran::minss(fortran::minss(2.F * ran, 2.F), factn), 0.F);
            const float dfcor =
                0.5F * (((cap * xlimp) * (act0 - act1)) - ((can * xlimn) * (act3 - act2)));
            if (binp) {
                imatda(id, is) = imatda(id, is) + (ddi * cap);
                imatua(id, is) = imatua(id, is) + (ddi * can);
                imatda(idp, is) = imatda(idp, is) - (ddi * can);
                imatla(idp, is) = imatla(idp, is) - (ddi * cap);
                imatra(id, is) = imatra(id, is) - (ddi * dfcor);
                imatra(idp, is) = imatra(idp, is) + (ddi * dfcor);
            } else {
                imatda(id, is) = imatda(id, is) + (ddi * cap);
                imatra(id, is) = imatra(id, is) - ((ddi * can) * acp);
                if (idp != 0) {
                    imatra(id, is) = imatra(id, is) - (ddi * dfcor);
                }
            }
            if (idp == 0) {
                if constexpr (model::kRecordAdddis) {
                    leakc1(id, is) = cap;
                }
            }
        }
    });

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 80) {
        const int unit = m.ocpcomm4.printf;
        io.write(unit, "(' SWFLXD: POINT  ISSTOP  :',2I5)") << ind1 << isstop;
        io.write(unit, "(' SWFLXD: CDD            :',E12.4)") << c3.pnums(6);
        io.write(unit, "*");
        io.write(unit, "*") << " matrix coefficients in SWFLXD";
        io.write(unit, "*");
        io.write(unit, "*") << "   IS ID      IMATLA      IMATDA      IMATUA      IMATRA     CAD";
        for (int is = 1; is <= isstop; ++is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(unit, "(1X,2I4,4X,4E12.4,E10.2)")
                    << is << id << imatla(id, is) << imatda(id, is) << imatua(id, is)
                    << imatra(id, is) << cad(id, is, 1);
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
// Out of line, so that on a device its registers don't weigh on the sweep
// with the other schemes in directional space.
__attribute__((noinline)) BARRACUDA_HD void swflxd(model::Sweep& m, fortran::Io& io,
                                                   const float* cad_, float* imatla_,
                                                   float* imatda_, float* imatua_, float* imatra_,
                                                   const float* ac2_, float dd, const bool* anybin_,
                                                   float* leakc1_, const int* idcmin_,
                                                   const int* idcmax_, int isstop) {
    swflxd_body(m, io, cad_, imatla_, imatda_, imatua_, imatra_, ac2_, dd, anybin_, leakc1_,
                idcmin_, idcmax_, isstop);
}
#endif

void swflxd(model::Modules& m, fortran::Io& io, const float* cad_, float* imatla_, float* imatda_,
            float* imatua_, float* imatra_, const float* ac2_, float dd, const bool* anybin_,
            float* leakc1_, const int* idcmin_, const int* idcmax_, int isstop) {
    swflxd_body(m, io, cad_, imatla_, imatda_, imatua_, imatra_, ac2_, dd, anybin_, leakc1_,
                idcmin_, idcmax_, isstop);
}

}  // namespace barracuda::swan
