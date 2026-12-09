// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn, without the MPI barrier that the serial build
// leaves out.

#include "command/swsync.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void swsync(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSYNC");
    }
}

}  // namespace barracuda::swan
