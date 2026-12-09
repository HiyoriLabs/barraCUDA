// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/inreal.hpp"

#include "command/indble.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void inreal(model::Modules& m, fortran::Io& io, std::string_view naam, float& r,
            std::string_view kont, float rsta) {
    static int ient = 0;
    strace(m, io, ient, "INREAL");
    double rdbl = static_cast<double>(r);
    const double drsta = static_cast<double>(rsta);
    indble(m, io, naam, rdbl, kont, drsta);
    r = static_cast<float>(rdbl);
}

}  // namespace barracuda::swan
