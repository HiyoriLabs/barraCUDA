// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "grid/sinbtg.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

bool sinbtg(model::Modules& m, fortran::Io& io, float xp, float yp) {
    static int ient = 0;
    strace(m, io, ient, "SINBTG");
    const model::Swcomm2& c2 = m.swcomm2;
    bool sinbtg = true;
    if (c2.igtype(1) != 1) {
        return sinbtg;
    }
    const float xlenb = static_cast<float>(c2.mxg(1) - 1) * c2.dxg(1);
    const float ylenb = static_cast<float>(c2.myg(1) - 1) * c2.dyg(1);
    const float btol = 0.01F * (xlenb + ylenb);
    const float xb = ((xp - c2.xpg(1)) * c2.cospg(1)) + ((yp - c2.ypg(1)) * c2.sinpg(1));
    const float yb = -((xp - c2.xpg(1)) * c2.sinpg(1)) + ((yp - c2.ypg(1)) * c2.cospg(1));
    if (xb < -btol) {
        sinbtg = false;
    }
    if (xb > xlenb + btol) {
        sinbtg = false;
    }
    if (yb < -btol) {
        sinbtg = false;
    }
    if (yb > ylenb + btol) {
        sinbtg = false;
    }
    return sinbtg;
}

}  // namespace barracuda::swan
