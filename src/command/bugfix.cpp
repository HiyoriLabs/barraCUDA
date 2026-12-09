// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/bugfix.hpp"

namespace barracuda::swan {

void bugfix(model::Modules& m, char fixabc) {
    auto& vertxt = m.ocpcomm2.vertxt;
    const int len = static_cast<int>(vertxt.len());
    for (int ic = len; ic >= 1; --ic) {
        if (vertxt(ic) != ' ') {
            // SWAN stores past the end of VERTXT when its last character is
            // not blank, which is undefined; the port leaves VERTXT as it is.
            if (ic < len) {
                vertxt(ic + 1) = fixabc;
            }
            return;
        }
    }
}

}  // namespace barracuda::swan
