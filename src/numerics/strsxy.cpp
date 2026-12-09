// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/strsxy.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void strsxy(model::Sweep& m, fortran::Io& io, int isstop, const int* idcmin_,
                         const int* idcmax_, const float* cax_, const float* cay_,
                         const float* ac2_, const float* ac1_, float* imatra_, float* imatda_,
                         const float* rdx_, const float* rdy_, const float* obredf_, float* trac0_,
                         float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax,
                                                           const StencilVelocities& cay)) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "STRSXY");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
#ifndef BARRACUDA_DEVICE_FAST
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
#endif
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 3> ac1(ac1_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<const float, 3> obredf(obredf_, {mdc, msc, 2});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});
    const auto& kcgrd = c3.kcgrd;
    const auto& coslat = c3.coslat;
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    const auto write_matrices = [&] {
        io.write(m.ocpcomm4.printf, "*") << "IS ID IDDUM     IMATDA    IMATRA";
        for (int is = 1; is <= isstop; ++is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(m.ocpcomm4.printf, "(3I3,2E12.4)")
                    << is << iddum << id << imatda(id, is) << imatra(id, is);
            }
        }
    };
    if (testfl && itest >= 120) {
        io.write(m.ocpcomm4.printf, "*") << " Initial matrix coefficients at STRSXY : ";
        write_matrices();
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        const int ind2 = kcgrd(2);
        const int ind3 = kcgrd(3);
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            float tcf1 = 1.F;
            float tcf2 = 1.F;
            if (c3.numobs > 0) {
                tcf1 = obredf(id, is, 1);
                tcf2 = obredf(id, is, 2);
                if (testfl && itest >= 80) {
                    io.write(m.ocpcomm4.printf, "(' STRSXY obst ',3(1X,I5),2(1X,E10.4))")
                        << kcgrd(1) << id << is << tcf1 << tcf2;
                }
            }

            const float fxy1 =
                ((rdx(1) + rdx(2)) * cax(id, is, 1)) + ((rdy(1) + rdy(2)) * cay(id, is, 1));
            float fxy2 = 0.F;
            if (m.swcomm4.kspher == 0) {
                fxy2 = (((((rdx(1) * cax(id, is, 2)) * tcf1) * ac2(id, is, ind2)) +
                         (((rdx(2) * cax(id, is, 3)) * tcf2) * ac2(id, is, ind3))) +
                        (((rdy(1) * cay(id, is, 2)) * tcf1) * ac2(id, is, ind2))) +
                       (((rdy(2) * cay(id, is, 3)) * tcf2) * ac2(id, is, ind3));
            } else {
                // Spherical coordinates. TRSCF(1) is never used.
                fortran::Fixed<float, 3> trscf;
                trscf(2) = tcf1;
                trscf(3) = tcf2;
                for (int ic = 2; ic <= 3; ++ic) {
                    fxy2 =
                        (fxy2 +
                         (((rdx(ic - 1) * cax(id, is, ic)) * trscf(ic)) * ac2(id, is, kcgrd(ic)))) +
                        (((((rdy(ic - 1) * cay(id, is, ic)) * trscf(ic)) * ac2(id, is, kcgrd(ic))) *
                          coslat(ic)) /
                         coslat(1));
                }
            }

            // FXY2 is known and goes to IMATRA; FXY1 multiplies the unknown
            // and goes to IMATDA. RDTIM is double precision.
            float acold = 0.F;
            if (c3.nstatc == 1) {
                acold = c3.itermx == 1 ? ac2(id, is, kcgrd(1)) : ac1(id, is, kcgrd(1));
                imatra(id, is) = static_cast<float>(static_cast<double>(imatra(id, is) + fxy2) +
                                                    (static_cast<double>(acold) * c2.rdtim));
                imatda(id, is) =
                    static_cast<float>(static_cast<double>(imatda(id, is) + fxy1) + c2.rdtim);
                // TRAC0 and TRAC1 hold the material derivative of the
                // action density.
                if constexpr (model::kRecordAdddis) {
                    trac0(id, is, 1) =
                        static_cast<float>(static_cast<double>(trac0(id, is, 1) - fxy2) -
                                           (static_cast<double>(acold) * c2.rdtim));
                    trac1(id, is, 1) =
                        static_cast<float>(static_cast<double>(trac1(id, is, 1) + fxy1) + c2.rdtim);
                }
            } else {
                imatra(id, is) = imatra(id, is) + fxy2;
                imatda(id, is) = imatda(id, is) + fxy1;
                if constexpr (model::kRecordAdddis) {
                    trac0(id, is, 1) = trac0(id, is, 1) - fxy2;
                    trac1(id, is, 1) = trac1(id, is, 1) + fxy1;
                }
            }

            if (itest >= 150 && testfl) {
                if (c3.nstatc == 1) {
                    io.write(m.ocpcomm4.printf, "(' - ID FXY1 FXY2 ACOLD:', I4, 3(1X,E12.4))")
                        << id << fxy1 << fxy2 << acold;
                } else {
                    io.write(m.ocpcomm4.printf, "(' - ID FXY1 FXY2:', I4, 2(1X,E12.4))")
                        << id << fxy1 << fxy2;
                }
            }
        }
    });

    if (testfl && itest >= 100) {
        io.write(m.ocpcomm4.printf, "*") << "  matrix coefficients at STRSXY : ";
        write_matrices();
    }
}

}  // namespace barracuda::swan
