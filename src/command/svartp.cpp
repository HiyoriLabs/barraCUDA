// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/svartp.hpp"

#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "command/wrnkey.hpp"

namespace barracuda::swan {

void svartp(model::Modules& m, fortran::Io& io, int& ivtype) {
    static int ient = 0;
    strace(m, io, ient, "SVARTP");

    ivtype = 0;
    inkeyw(m, io, "STA", "ZZZZ");
    for (int ivt = model::Swcomm1::nmovar; ivt >= 1; --ivt) {
        if (keywis(m, io, m.swcomm1.ovkeyw(ivt).view())) {
            ivtype = ivt;
            return;
        }
    }
    if (keywis(m, io, "PPER")) {
        ivtype = 12;
    }
    if (keywis(m, io, "RPER")) {
        ivtype = 28;
    }
    if (keywis(m, io, "DTM")) {
        ivtype = 31;
    }
    if (keywis(m, io, "FWID")) {
        ivtype = 33;
    }
    if (keywis(m, io, "OUT")) {
        ivtype = 98;
    }
    if (keywis(m, io, "ZZZZ")) {
        ivtype = 999;
    }
    if (ivtype == 0) {
        wrnkey(m, io);
    }
}

}  // namespace barracuda::swan
