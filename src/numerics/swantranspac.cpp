// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanTranspAc.ftn90.

#include "numerics/swantranspac.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "numerics/strsd.hpp"
#include "numerics/strssb.hpp"
#include "numerics/strssi.hpp"
#include "numerics/swangsecorr.hpp"
#include "numerics/swantranspx.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swantranspac(model::Sweep& m, fortran::Io& io, float* amat_, float* rhs_,
                               float* leakcf_, const float* ac2_, const float* ac1_,
                               const float* cgo_, const float* cax_, const float* cay_,
                               const float* cad_, const float* cas_, const bool* anybin_,
                               const float* rdx_, const float* rdy_, const float* spcsig_,
                               const float* spcdir_, const float* obredf_, const int* idcmin_,
                               const int* idcmax_, const int* iscmin_, const int* iscmax_,
                               int iddlow, int iddtop, int isslow, int isstop, bool* anyblk_,
                               float* trac0_, float* trac1_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanTranspAc");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<float, 3> amat(amat_, {mdc, msc, 5});
    const fortran::ArrayView<float, 2> leakcf(leakcf_, {mdc, msc});
    const fortran::ArrayView<float, 2> rhs(rhs_, {mdc, msc});
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});

    // set matrix and right-hand side to zero
    for (int k = 1; k <= 5; ++k) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { amat(id, is, k) = 0.F; });
    }
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { rhs(id, is) = 0.F; });

    // set leak and transport coefficients to zero, which only ADDDIS reads
    if constexpr (model::kRecordAdddis) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { leakcf(id, is) = 0.F; });
        for (int ip = 1; ip <= mtrnp; ++ip) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { trac0(id, is, ip) = 0.F; });
        }
        for (int ip = 1; ip <= mtrnp; ++ip) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { trac1(id, is, ip) = 0.F; });
        }
    }

    // compute transport in x-y space
    swantranspx(m, io, amat_, rhs_, ac2_, ac1_, cax_, cay_, rdx_, rdy_, obredf_, idcmin_, idcmax_,
                isslow, isstop, trac0_, trac1_);

    // add GSE correction, if appropriate
    if (m.swcomm4.wavage > 0.F) {
        swangsecorr(m, io, rhs_, ac2_, cgo_, spcdir_, idcmin_, idcmax_, isslow, isstop, trac0_);
    }

    // compute transport in theta space
    if (c3.irefr != 0) {
        strsd(m, io, c3.ddir, idcmin_, idcmax_, cad_, amat.at(1, 1, 4), amat.at(1, 1, 1),
              amat.at(1, 1, 5), rhs_, ac2_, isstop, anybin_, leakcf_, trac0_, trac1_);
    }

    // compute transport in sigma space
    if ((m.swcomm2.dyndep || c3.icur != 0) && c3.itfre != 0) {
        if (static_cast<int>(c3.pnums(8)) == 1) {
            // implicit scheme
            strssi(m, io, spcsig_, cas_, amat.at(1, 1, 2), amat.at(1, 1, 1), amat.at(1, 1, 3),
                   anybin_, rhs_, ac2_, iscmin_, iscmax_, iddlow, iddtop, trac0_, trac1_);
        } else if (static_cast<int>(c3.pnums(8)) == 2) {
            // explicit scheme
            BARRACUDA_HOST_VIA_MODULES(
                m, strssb(full, io, iddlow, iddtop, idcmin_, idcmax_, isstop, cax_, cay_, cas_,
                          ac2_, spcsig_, rhs_, anyblk_, rdx_, rdy_, trac0_));
        }
    }
}

}  // namespace barracuda::swan
