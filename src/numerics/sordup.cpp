// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/sordup.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sordup(model::Sweep& m, fortran::Io& io, int isstop, const int* idcmin_,
                         const int* idcmax_, const float* cax_, const float* cay_,
                         const float* ac2_, float* imatra_, float* imatda_, const float* rdx_,
                         const float* rdy_, float* trac0_,
                         float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax,
                                                           const StencilVelocities& cay)) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SORDUP");
    }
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
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});
    const auto& kcgrd = c3.kcgrd;
    const auto& coslat = c3.coslat;
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    if (c3.nstatc == 1) {
        msgerr(m, io, 3, "SORDUP scheme is for stationary mode only.");
    }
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
        io.write(m.ocpcomm4.printf, "*") << " Initial matrix coefficients at SORDUP : ";
        write_matrices();
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        const int ind2 = kcgrd(2);
        const int ind3 = kcgrd(3);
        const int ind6 = kcgrd(6);
        const int ind7 = kcgrd(7);
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            // The Courant numbers XMU and YMU; XNUM if the propagation is
            // mainly from point 3.
            fortran::Fixed<float, 7> xmu;
            fortran::Fixed<float, 7> ymu;
            for (const int ixy : {1, 2, 3, 6, 7}) {
                xmu(ixy) = (rdx(1) * cax(id, is, ixy)) + (rdy(1) * cay(id, is, ixy));
                ymu(ixy) = (rdx(2) * cax(id, is, ixy)) + (rdy(2) * cay(id, is, ixy));
            }
            const bool xnum = ymu(1) > xmu(1);

            // The same in either case.
            const auto spherical_rhs = [&] {
                const auto x_term = [&](int ind, int ic, int ixy, float weight) {
                    return ((ac2(id, is, ind) * cax(id, is, ic)) * rdx(ixy)) * weight;
                };
                const auto y_term = [&](int ind, int ic, int ixy, float weight) {
                    return (((ac2(id, is, ind) * cay(id, is, ic)) * rdy(ixy)) * coslat(ic)) *
                           weight;
                };
                const float x_part = ((x_term(ind2, 2, 1, 2.F) - x_term(ind6, 6, 1, 0.5F)) +
                                      x_term(ind3, 3, 2, 2.F)) -
                                     x_term(ind7, 7, 2, 0.5F);
                const float y_part = ((y_term(ind2, 2, 1, 2.F) - y_term(ind6, 6, 1, 0.5F)) +
                                      y_term(ind3, 3, 2, 2.F)) -
                                     y_term(ind7, 7, 2, 0.5F);
                return x_part + (y_part / coslat(1));
            };
            float fxy1 = 0.F;
            float fxy2 = 0.F;
            if (xnum) {
                fxy1 = (1.5F * xmu(1)) + (1.5F * ymu(1));
                if (m.swcomm4.kspher == 0) {
                    fxy2 = ((((ac2(id, is, ind2) * 2.F) * xmu(2)) -
                             ((ac2(id, is, ind6) * 0.5F) * xmu(6))) +
                            ((ac2(id, is, ind3) * 2.F) * ymu(3))) -
                           ((ac2(id, is, ind7) * 0.5F) * ymu(7));
                } else {
                    fxy2 = spherical_rhs();
                }
            } else {
                // Points 2 and 3, 6 and 7, and XMU and YMU swap roles.
                fxy1 = (1.5F * ymu(1)) + (1.5F * xmu(1));
                if (m.swcomm4.kspher == 0) {
                    fxy2 = ((((ac2(id, is, ind3) * 2.F) * ymu(3)) -
                             ((ac2(id, is, ind7) * 0.5F) * ymu(7))) +
                            ((ac2(id, is, ind2) * 2.F) * xmu(2))) -
                           ((ac2(id, is, ind6) * 0.5F) * xmu(6));
                } else {
                    fxy2 = spherical_rhs();
                }
            }

            if (testfl && itest >= 120) {
                io.write(m.ocpcomm4.prtest, "(2I3, 6(1X,E12.4))")
                    << id << is << cax(id, is, 2) << cay(id, is, 2) << ac2(id, is, ind2)
                    << cax(id, is, 3) << cay(id, is, 3) << ac2(id, is, ind3);
            }

            // FXY2 is known and goes to IMATRA; FXY1 multiplies the unknown
            // and goes to IMATDA.
            imatra(id, is) = imatra(id, is) + fxy2;
            imatda(id, is) = imatda(id, is) + fxy1;
            if constexpr (model::kRecordAdddis) {
                trac0(id, is, 1) = trac0(id, is, 1) - fxy2;
                trac1(id, is, 1) = trac1(id, is, 1) + fxy1;
            }

            if (itest >= 150 && testfl) {
                io.write(m.ocpcomm4.printf, "(' - ID FXY1 FXY2:', I4, 2(1X,E12.4))")
                    << id << fxy1 << fxy2;
            }
        }
    });

    if (testfl && itest >= 100) {
        io.write(m.ocpcomm4.printf, "*") << "  matrix coefficients at SORDUP : ";
        write_matrices();
    }
}

}  // namespace barracuda::swan
