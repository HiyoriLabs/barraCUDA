// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/separarea.hpp"

#include "command/ocpmix.hpp"
#include "grid/pvalid.hpp"

namespace barracuda::swan {

void separarea(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_, int& idir) {
    static int ient = 0;
    strace(m, io, ient, "SEPARAREA");
    const auto valid = [&](int jx, int jy) { return pvalid(m, io, jx, jy, kgrpnt_); };

    if (!valid(ix - 1, iy + 1) && !valid(ix, iy - 1)) {
        idir = 1;
    }
    if (!valid(ix - 1, iy - 1) && !valid(ix + 1, iy)) {
        idir = 2;
    }
    if (!valid(ix + 1, iy - 1) && !valid(ix, iy + 1)) {
        idir = 3;
    }
    if (!valid(ix + 1, iy + 1) && !valid(ix - 1, iy)) {
        idir = 4;
    }
    if (!valid(ix - 1, iy - 1) && !valid(ix, iy + 1)) {
        idir = 4;
    }
    if (!valid(ix + 1, iy - 1) && !valid(ix - 1, iy)) {
        idir = 1;
    }
    if (!valid(ix + 1, iy + 1) && !valid(ix, iy - 1)) {
        idir = 2;
    }
    if (!valid(ix - 1, iy + 1) && !valid(ix + 1, iy)) {
        idir = 3;
    }
}

}  // namespace barracuda::swan
