// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn.

#include "service/swbroadc.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void swbroadc(model::Modules& m, fortran::Io& io, void* /*iptr*/, int /*ilen*/, int /*itype*/) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBROADC");
    }

    if (!m.m_parall.parll) {
        return;
    }
    // The serial build has no MPI_BCAST here, so a parallel run returns too.
}

}  // namespace barracuda::swan
