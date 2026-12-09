// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/inintv.hpp"

#include "command/ignore.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void inintv(model::Modules& m, fortran::Io& io, std::string_view name, float& rvar,
            std::string_view kont, float rsta) {
    static int ient = 0;
    strace(m, io, ient, "ININTV");
    // SWAN leaves RI undefined, and reads it, when INREAL finds no value
    // with kont 'UNC' or 'RQI'; the port starts it at zero.
    float ri = 0.F;
    inreal(m, io, name, ri, kont, rsta);
    float fac = 1.F;
    if (m.ocpcomm1.chgval) {
        inkeyw(m, io, "STA", "S");
        if (keywis(m, io, "DA")) {
            fac = 24.F * 3600.F;
        } else if (keywis(m, io, "HR")) {
            fac = 3600.F;
        } else if (keywis(m, io, "MI")) {
            fac = 60.F;
        } else {
            ignore(m, io, "S");
            fac = 1.F;
        }
    }
    rvar = fac * ri;
}

}  // namespace barracuda::swan
