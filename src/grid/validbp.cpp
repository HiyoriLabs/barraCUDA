// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/validbp.hpp"

#include "command/ocpmix.hpp"
#include "grid/pvalid.hpp"

namespace barracuda::swan {

bool validbp(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_, int& wnp) {
    static int ient = 0;
    strace(m, io, ient, "VALIDBP");
    const auto valid = [&](int jx, int jy) { return pvalid(m, io, jx, jy, kgrpnt_); };

    bool validbp = true;
    wnp = 0;
    if (valid(ix - 1, iy)) {
        wnp = wnp + 1;
    }
    if (valid(ix, iy - 1)) {
        wnp = wnp + 1;
    }
    if (valid(ix + 1, iy)) {
        wnp = wnp + 1;
    }
    if (valid(ix, iy + 1)) {
        wnp = wnp + 1;
    }
    if (wnp == 0) {
        validbp = false;
    }
    if (wnp == 1) {
        validbp = false;
    }
    if ((wnp == 2) &&
        ((valid(ix, iy - 1) && valid(ix, iy + 1)) || (valid(ix - 1, iy) && valid(ix + 1, iy)) ||
         (valid(ix - 1, iy) && valid(ix, iy + 1) && !valid(ix - 1, iy + 1)) ||
         (valid(ix - 1, iy) && valid(ix, iy - 1) && !valid(ix - 1, iy - 1)) ||
         (valid(ix + 1, iy) && valid(ix, iy - 1) && !valid(ix + 1, iy - 1)) ||
         (valid(ix + 1, iy) && valid(ix, iy + 1) && !valid(ix + 1, iy + 1)))) {
        validbp = false;
    }
    if ((wnp == 3) && ((!valid(ix - 1, iy) && !valid(ix + 1, iy - 1) && !valid(ix + 1, iy + 1)) ||
                       (!valid(ix + 1, iy) && !valid(ix - 1, iy - 1) && !valid(ix - 1, iy + 1)) ||
                       (!valid(ix, iy - 1) && !valid(ix - 1, iy + 1) && !valid(ix + 1, iy + 1)) ||
                       (!valid(ix, iy + 1) && !valid(ix - 1, iy - 1) && !valid(ix + 1, iy - 1)))) {
        validbp = false;
    }
    return validbp;
}

}  // namespace barracuda::swan
