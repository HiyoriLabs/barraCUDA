// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "solver/swacc.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

void swacc(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* ac2old_,
           float* acnrms_, int isstop, const int* idcmin_, const int* idcmax_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWACC");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> ac2old(ac2old_, {mdc, msc});
    const fortran::ArrayView<float, 1> acnrms(acnrms_, {2});

    for (int is = 1; is <= isstop; ++is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

            // determine infinity norms |ac2 - ac2old| and |ac2|. A NaN fails
            // the tests, so it never replaces a norm, as in SWAN.
            const float diffac = std::abs(ac2(id, is, c3.kcgrd(1)) - ac2old(id, is));
            if (diffac > acnrms(1)) {
                acnrms(1) = diffac;
            }
            if (std::abs(ac2(id, is, c3.kcgrd(1))) > acnrms(2)) {
                acnrms(2) = std::abs(ac2(id, is, c3.kcgrd(1)));
            }
        }
    }
}

}  // namespace barracuda::swan
