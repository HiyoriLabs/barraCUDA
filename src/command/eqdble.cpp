// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/eqdble.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

bool eqdble(model::Modules& m, fortran::Io& io, double dble1, double dble2) {
    static int ient = 0;
    strace(m, io, ient, "EQDBLE");
    bool result = false;
    if (!(dble1 != dble2)) {
        result = true;
    }
    return result;
}

}  // namespace barracuda::swan
