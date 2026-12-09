// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/initvd.hpp"

#include "command/ignore.hpp"
#include "command/indble.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void initvd(model::Modules& m, fortran::Io& io, std::string_view name, double& rvar,
            std::string_view kont, double rsta) {
    static int ient = 0;
    strace(m, io, ient, "INITVD");
    // SWAN leaves RI undefined, and reads it, when INDBLE finds no value
    // with kont 'UNC' or 'RQI'; the port starts it at zero.
    double ri = 0.;
    indble(m, io, name, ri, kont, rsta);
    double fac = 1.;
    if (m.ocpcomm1.chgval) {
        inkeyw(m, io, "STA", "S");
        // The factors are single-precision constants, all exact.
        if (keywis(m, io, "DA")) {
            fac = static_cast<double>(24.F * 3600.F);
        } else if (keywis(m, io, "HR")) {
            fac = 3600.;
        } else if (keywis(m, io, "MI")) {
            fac = 60.;
        } else {
            ignore(m, io, "S");
            fac = 1.;
        }
    }
    rvar = fac * ri;
}

}  // namespace barracuda::swan
