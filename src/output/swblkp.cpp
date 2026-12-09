// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swblkp.hpp"

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void swblkp(model::Modules& m, fortran::Io& io, int* oqi_, const int* ivtyp_, int mxk, int myk,
            const int* voqr_, const float* voq_, const int* ionod_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBLKP");
    }
    auto& od = m.outp_data;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<int, 1> oqi(oqi_, {4});
    const fortran::ArrayView<const int, 1> ivtyp(ivtyp_, {oqi(3)});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<const float, 2> voq(voq_,
                                                 {static_cast<fortran::Index>(mxk) * myk, assumed});
    const fortran::ArrayView<const int, 1> ionod(ionod_, {assumed});

    int nref = oqi(1);
    if (nref == 0) {
        m.ocpcomm2.filenm = od.outp_files(oqi(2));
        int iostat = -1;
        for_(m, io, nref, m.ocpcomm2.filenm, "UU", iostat);
        if (stpnow(m, io)) {
            return;
        }
        oqi(1) = nref;
        od.outp_files(oqi(2)) = m.ocpcomm2.filenm;
    }
    const int nvar = oqi(3);
    const int iproc = m.m_parall.inode;
    for (int jvar = 1; jvar <= nvar; ++jvar) {
        const int ivtype = ivtyp(jvar);
        for (int iyk = 1; iyk <= myk; ++iyk) {
            const int ip = (iyk - 1) * mxk;
            for (int ixk = 1; ixk <= mxk; ++ixk) {
                if (ionod(ip + ixk) == iproc) {
                    io.write_unformatted(nref) << voq(ip + ixk, voqr(ivtype));
                }
            }
        }
        if (m.swcomm1.ovsvty(ivtype) >= 3) {
            for (int iyk = 1; iyk <= myk; ++iyk) {
                const int ip = (iyk - 1) * mxk;
                for (int ixk = 1; ixk <= mxk; ++ixk) {
                    if (ionod(ip + ixk) == iproc) {
                        io.write_unformatted(nref) << voq(ip + ixk, voqr(ivtype) + 1);
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
