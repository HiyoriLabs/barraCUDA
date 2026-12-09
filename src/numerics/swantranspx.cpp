// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanTranspX.ftn90.

#include "numerics/swantranspx.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "model/mesh.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swantranspx(model::Sweep& m, fortran::Io& io, float* amat_, float* rhs_,
                              const float* ac2_, const float* ac1_, const float* cax_,
                              const float* cay_, const float* rdx_, const float* rdy_,
                              const float* obredf_, const int* idcmin_, const int* idcmax_,
                              int isslow, int isstop, float* trac0_, float* trac1_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanTranspX");
    }
    const auto g = BARRACUDA_MESH(m);
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int nverts = g.nverts();
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const float, 3> ac1(ac1_, {mdc, msc, nverts});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, nverts});
    const fortran::ArrayView<float, 3> amat(amat_, {mdc, msc, 5});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, c3.icmax});
    const fortran::ArrayView<const float, 3> obredf(obredf_, {mdc, msc, 2});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {2});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {2});
    const fortran::ArrayView<float, 2> rhs(rhs_, {mdc, msc});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});

    const int iv1 = g.vs(1);
    const int iv2 = g.vs(2);
    const int iv3 = g.vs(3);

    float fac1 = 0.F;
    float fac2 = 0.F;
    if (m.swcomm4.kspher == 0) {
        fac1 = 1.F;
        fac2 = 1.F;
    } else {
        fac1 = c3.coslat(2) / c3.coslat(1);
        fac2 = c3.coslat(3) / c3.coslat(1);
    }

    // Each frequency on one lane, as in STRSXY.
    fortran::do_concurrent(isslow, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

            // compute the contributions based on the lowest order upwind
            // scheme
            const float asum =
                ((rdx(1) + rdx(2)) * cax(id, is, 1)) + ((rdy(1) + rdy(2)) * cay(id, is, 1));

            const float rsum = ((((rdx(1) * cax(id, is, 2)) + ((rdy(1) * cay(id, is, 2)) * fac1)) *
                                 obredf(id, is, 1)) *
                                ac2(id, is, iv2)) +
                               ((((rdx(2) * cax(id, is, 3)) + ((rdy(2) * cay(id, is, 3)) * fac2)) *
                                 obredf(id, is, 2)) *
                                ac2(id, is, iv3));

            // build the system
            amat(id, is, 1) = amat(id, is, 1) + asum;
            rhs(id, is) = rhs(id, is) + rsum;

            if constexpr (model::kRecordAdddis) {
                trac0(id, is, 1) = trac0(id, is, 1) - rsum;
                trac1(id, is, 1) = trac1(id, is, 1) + asum;
            }

            if (c3.nstatc == 1) {
                float acold = 0.F;
                if (c3.itermx == 1) {
                    acold = ac2(id, is, iv1);
                } else {
                    acold = ac1(id, is, iv1);
                }

                // RDTIM is double precision.
                amat(id, is, 1) =
                    static_cast<float>(static_cast<double>(amat(id, is, 1)) + c2.rdtim);
                rhs(id, is) = static_cast<float>(static_cast<double>(rhs(id, is)) +
                                                 (static_cast<double>(acold) * c2.rdtim));

                if constexpr (model::kRecordAdddis) {
                    trac0(id, is, 1) = static_cast<float>(static_cast<double>(trac0(id, is, 1)) -
                                                          (static_cast<double>(acold) * c2.rdtim));
                    trac1(id, is, 1) =
                        static_cast<float>(static_cast<double>(trac1(id, is, 1)) + c2.rdtim);
                }
            }
        }
    });
}

}  // namespace barracuda::swan
