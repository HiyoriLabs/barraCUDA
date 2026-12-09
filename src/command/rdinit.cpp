// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/rdinit.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void rdinit(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    strace(m, io, ient, "RDINIT");
    auto& c1 = m.ocpcomm1;
    c1.kar = ";";
    c1.karnr = model::Ocpcomm1::lineln + 1;
    c1.eltype = "USED";
    c1.blank = "    ";
}

}  // namespace barracuda::swan
