// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/rescale.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

BARRACUDA_HD void rescale(model::Sweep& m, fortran::Io& io, float* ac2_, int isstop,
                          const int* idcmin_, const int* idcmax_, int* nrscal_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "RESCALE");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, c3.msc, c3.mcgrd});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {c3.msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {c3.msc});
    const fortran::ArrayView<int, 1> nrscal(nrscal_, {c3.mcgrd});
    const int kcgrd = c3.kcgrd(1);

    // Each frequency's densities are rescaled on their own, so the lanes share
    // the frequencies out, each summing its own in SWAN's order. NRSCAL, the
    // count of negative densities, is summed after them.
    fortran::Automatic<int, 1> negatives({c3.msc}, 0);
    fortran::do_concurrent(1, isstop, [&](int is) {
        float atot = 0.F;
        float atotp = 0.F;
        float factor = 0.F;
        bool negval = false;
        int count = 0;
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            atot = atot + ac2(id, is, kcgrd);
            if (ac2(id, is, kcgrd) < 0.F) {
                count = count + 1;
                negval = true;
            } else {
                atotp = atotp + ac2(id, is, kcgrd);
            }
        }
        negatives(is) = count;
        if (negval) {
            if (atotp < 1.E-15F) {
                atotp = 1.E-15F;
            }
            factor = atot / atotp;
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                if (ac2(id, is, kcgrd) < 0.F) {
                    ac2(id, is, kcgrd) = 0.F;
                }
                if (factor >= 0.F) {
                    ac2(id, is, kcgrd) = factor * ac2(id, is, kcgrd);
                }
            }
            if (m.ocpcomm4.itest >= 120 && m.swcomm4.testfl) {
                io.write(m.ocpcomm4.printf,
                         "(' Rescale in Point, Isig, Factor, ATOT, ATOTP:',3I4,3(1X,E11.4))")
                    << (c3.ixcgrd(1) + m.m_parall.mxf) - 2 << (c3.iycgrd(1) + m.m_parall.myf) - 2
                    << is << factor << atot << atotp;
            }
        }
    });
    for (int is = 1; is <= isstop; ++is) {
        nrscal(kcgrd) = nrscal(kcgrd) + negatives(is);
    }
}

}  // namespace barracuda::swan
