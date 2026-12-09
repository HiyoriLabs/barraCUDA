// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/readxy.hpp"

#include "command/indble.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void readxy(model::Modules& m, fortran::Io& io, std::string_view namx, std::string_view namy,
            float& xx, float& yy, std::string_view kont, float xsta, float ysta) {
    static int ient = 0;
    strace(m, io, ient, "READXY");
    model::Swcomm2& c2 = m.swcomm2;
    // XTMP and YTMP are undefined in SWAN when kont is 'UNC' and no value
    // stands, as INDBLE then leaves them as they are; the port starts them
    // at zero.
    double xtmp = 0.;
    double ytmp = 0.;
    indble(m, io, namx, xtmp, kont, static_cast<double>(xsta) + static_cast<double>(c2.xoffs));
    if (m.ocpcomm1.chgval) {
        indble(m, io, namy, ytmp, "REQ", static_cast<double>(ysta) + static_cast<double>(c2.yoffs));
    } else {
        indble(m, io, namy, ytmp, kont, static_cast<double>(ysta) + static_cast<double>(c2.yoffs));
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
}

}  // namespace barracuda::swan
