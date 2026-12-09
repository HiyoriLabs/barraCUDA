// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/refixy.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void refixy(model::Modules& m, fortran::Io& io, int nds, float& xx, float& yy, int& ierr) {
    static int ient = 0;
    strace(m, io, ient, "REFIXY");
    model::Swcomm2& c2 = m.swcomm2;
    double xtmp = 0.;
    double ytmp = 0.;
    {
        fortran::Transfer read = io.read(nds, "*", fortran::Handles{.end = true, .error = true});
        read >> xtmp >> ytmp;
        const int iostat = read.finish();
        if (iostat == fortran::kIostatEnd) {
            ierr = -1;
            return;
        }
        if (iostat != 0) {
            ierr = -2;
            return;
        }
    }
    if (!c2.lxoffs) {
        c2.xoffs = static_cast<float>(xtmp);
        c2.yoffs = static_cast<float>(ytmp);
        c2.lxoffs = true;
    }
    if (!eqreal(m, io, c2.xoffs, static_cast<float>(xtmp))) {
        xx = static_cast<float>(xtmp - static_cast<double>(c2.xoffs));
    } else if (c2.optg == 3) {
        xx = 1.E-5F;
    } else {
        xx = 0.F;
    }
    if (!eqreal(m, io, c2.yoffs, static_cast<float>(ytmp))) {
        yy = static_cast<float>(ytmp - static_cast<double>(c2.yoffs));
    } else if (c2.optg == 3) {
        yy = 1.E-5F;
    } else {
        yy = 0.F;
    }
    ierr = 0;
}

}  // namespace barracuda::swan
