// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanparll.ftn.

#include "service/swgather.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void swgather(model::Modules& m, fortran::Io& io, void* /*ioptr*/, int iolen, void* /*iiptr*/,
              int /*iilen*/, int /*itype*/) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWGATHER");
    }

    if (!m.m_parall.parll) {
        return;
    }

    // The serial build has no MPI_GATHER of the counts of each node, ICOUNT,
    // which it allocates and then reads undefined; zero stands in for them.
    // Their displacements, IDSPLC, are not used.
    if (m.m_parall.iammaster) {
        const int total = 0;
        if (total > iolen) {
            msgerr(m, io, 4, "Not enough space allocated for gathered data");
            return;
        }
    }
}

}  // namespace barracuda::swan
