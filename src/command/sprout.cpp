// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/sprout.hpp"

#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "command/swreoq.hpp"
#include "command/swreps.hpp"

namespace barracuda::swan {

void sprout(model::Modules& m, fortran::Io& io, bool& found, const float* botlev_,
            const float* watlev_) {
    static int ient = 0;
    strace(m, io, ient, "SPROUT");
    found = false;
    swreps(m, io, found, botlev_, watlev_);
    if (stpnow(m, io) || found) {
        return;
    }
    swreoq(m, io, found);
    if (stpnow(m, io) || found) {
        return;
    }
    if (keywis(m, io, "SIT") || keywis(m, io, "PLA")) {
        msgerr(m, io, 2, "Keyword SITES is no longer maintained");
        found = true;
        return;
    }
    if (keywis(m, io, "LIN")) {
        msgerr(m, io, 2, "Keyword LINE is no longer maintained");
        found = true;
    }
}

}  // namespace barracuda::swan
