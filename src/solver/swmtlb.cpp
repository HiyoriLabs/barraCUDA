// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/swmtlb.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void swmtlb(model::Modules& m, fortran::Io& io, int n1, int n2, int& m1, int& m2) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWMTLB");
    }

    // OMP_GET_NUM_THREADS and OMP_GET_THREAD_NUM are compiled out.
    const int nth = 1;
    const int id = 0;
    const int nch = (n2 - n1 + 1) / nth;
    m1 = (id * nch) + n1;
    m2 = ((id + 1) * nch) + n1 - 1;
    if (id == nth - 1) {
        m2 = n2;
    }
}

}  // namespace barracuda::swan
