// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/windp3.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"

namespace barracuda::swan {

BARRACUDA_HD void windp3(model::Sweep& m, fortran::Io& io, int isstop, const float* alimw_,
                         float* ac2_, const bool* groww_, const int* idcmin_, const int* idcmax_) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const fortran::ArrayView<const float, 2> alimw(alimw_, {mdc, msc});
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<const bool, 2> groww(groww_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "WINDP3");
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = ((iddum - 1 + mdc) % mdc) + 1;
            const float ac2cen = ac2(id, is, k1);
            if (groww(id, is) && ac2cen > alimw(id, is)) {
                ac2(id, is, k1) = alimw(id, is);
            }
            if (!groww(id, is) && ac2cen < alimw(id, is)) {
                ac2(id, is, k1) = alimw(id, is);
            }
            if (testfl && itest >= 50) {
                io.write(m.ocpcomm4.printf, "(' WINDP3 : IS ID GROWW AC2CEN ALIM:',2I4,L4,2E12.4)")
                    << is << id << groww(id, is) << ac2cen << alimw(id, is);
            }
        }
    });

    if (testfl && itest >= 50) {
        io.write(m.ocpcomm4.printf, "(' WINDP3 : POINT ISSTOP MSC MDC MCGRD :',5I5)")
            << c.kcgrd(1) << isstop << msc << mdc << c.mcgrd;
    }
}

}  // namespace barracuda::swan
