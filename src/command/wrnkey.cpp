// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/wrnkey.hpp"

#include <string>

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void wrnkey(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    strace(m, io, ient, "WRNKEY");
    auto& c1 = m.ocpcomm1;
    msgerr(m, io, 2, "Illegal keyword: " + std::string(c1.keywrd.view()));
    c1.eltype = "USED";
}

}  // namespace barracuda::swan
