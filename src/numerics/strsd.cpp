// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/strsd.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void strsd(model::Sweep& m, fortran::Io& io, float dd, const int* idcmin_,
                        const int* idcmax_, const float* cad_, float* imatla_, float* imatda_,
                        float* imatua_, float* imatra_, const float* ac2_, int isstop,
                        const bool* anybin_, float* leakc1_, float* trac0_, float* trac1_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "STRSD");
    }
    // Not c3: C1, C2 and C3 are the velocities at three directions here.
    const auto& swcomm3 = m.swcomm3;
    const int mdc = swcomm3.mdc;
    const int msc = swcomm3.msc;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> cad(cad_, {mdc, msc, swcomm3.icmax});
    const fortran::ArrayView<float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, swcomm3.mcgrd});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<float, 2> leakc1(leakc1_, {mdc, msc});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});
    const auto& kcgrd = swcomm3.kcgrd;
    const bool fulcir = swcomm3.fulcir;

    const float pnh = 1.F / (2.F * dd);
    const float pn1 = (1.F - swcomm3.pnums(6)) * pnh;
    const float pn2 = (1.F + swcomm3.pnums(6)) * pnh;

    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            const float c2 = cad(id, is, 1);
            const bool bin2 = anybin(id, is);
            if (bin2) {
                // The neighbouring directions; on a sector, none beyond its
                // edges (index 0).
                int iidm = 0;
                float c1 = c2;
                bool bin1 = false;
                float a1 = 0.F;
                if (fulcir || id > 1) {
                    iidm = fortran::mod(iddum - 2 + mdc, mdc) + 1;
                    c1 = cad(iidm, is, 1);
                    bin1 = anybin(iidm, is);
                    if (!bin1) {
                        a1 = ac2(iidm, is, kcgrd(1));
                    }
                }
                int iidp = 0;
                float c3 = c2;
                bool bin3 = false;
                float a3 = 0.F;
                if (fulcir || id < mdc) {
                    iidp = fortran::mod(iddum + mdc, mdc) + 1;
                    c3 = cad(iidp, is, 1);
                    bin3 = anybin(iidp, is);
                    if (!bin3) {
                        a3 = ac2(iidp, is, kcgrd(1));
                    }
                }

                // The lower diagonal and the diagonal.
                float pcd1 = 0.F;
                float pcd2 = 0.F;
                if (c1 > 1.E-8F && c2 > 1.E-8F) {
                    pcd1 = pn2 * c1;
                    pcd2 = pn1 * c2;
                } else if (c1 < -1.E-8F && c2 < -1.E-8F) {
                    pcd1 = pn1 * c1;
                    pcd2 = pn2 * c2;
                } else {
                    pcd1 = pnh * c1;
                    pcd2 = pnh * c2;
                }
                float rhs12 = 0.F;
                float diag12 = 0.F;
                if (iidm == 0 && c2 < 0.F) {
                    // Fully upwind at the edge of the sector.
                    diag12 = -pcd1 - pcd2;
                    if constexpr (model::kRecordAdddis) {
                        leakc1(id, is) = -c2;
                    }
                } else {
                    diag12 = -pcd2;
                    if (bin1) {
                        imatla(id, is) = imatla(id, is) - pcd1;
                    } else {
                        rhs12 = pcd1 * a1;
                    }
                }

                // The diagonal and the upper diagonal.
                float pcd3 = 0.F;
                if (c2 > 1.E-8F && c3 > 1.E-8F) {
                    pcd2 = pn2 * c2;
                    pcd3 = pn1 * c3;
                } else if (c2 < -1.E-8F && c3 < -1.E-8F) {
                    pcd2 = pn1 * c2;
                    pcd3 = pn2 * c3;
                } else {
                    pcd2 = pnh * c2;
                    pcd3 = pnh * c3;
                }
                float rhs23 = 0.F;
                float diag23 = 0.F;
                if (iidp == 0 && c2 > 0.F) {
                    // Fully upwind at the edge of the sector.
                    diag23 = pcd2 + pcd3;
                    if constexpr (model::kRecordAdddis) {
                        leakc1(id, is) = c2;
                    }
                } else {
                    diag23 = pcd2;
                    if (bin3) {
                        imatua(id, is) = imatua(id, is) + pcd3;
                    } else {
                        rhs23 = -(pcd3 * a3);
                    }
                }
                imatda(id, is) = (imatda(id, is) + diag12) + diag23;
                imatra(id, is) = (imatra(id, is) + rhs12) + rhs23;
                if constexpr (model::kRecordAdddis) {
                    trac0(id, is, 2) = (trac0(id, is, 2) - rhs12) - rhs23;
                    trac1(id, is, 2) = (trac1(id, is, 2) + diag12) + diag23;
                }
            }
        }
    });

    if (m.ocpcomm4.itest >= 80 && m.swcomm4.testfl) {
        io.write(m.ocpcomm4.printf, "(' FULL CIRCLE                   ',L4)") << fulcir;
        io.write(m.ocpcomm4.printf, "(' STRSD :POINT ISTOP CDD      :',2I5,E12.4)")
            << kcgrd(1) << isstop << swcomm3.pnums(6);
        io.write(m.ocpcomm4.printf, "(' STRSD : PN1 PN2 PNH DD      :',4E12.4)")
            << pn1 << pn2 << pnh << dd;
    }
}

}  // namespace barracuda::swan
