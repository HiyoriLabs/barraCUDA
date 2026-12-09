// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "boundary/bounpt.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

bool bounpt(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_) {
    static int ient = 0;
    strace(m, io, ient, "BOUNPT");
    const model::Swcomm3& c3 = m.swcomm3;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    if (ix <= 0 || iy <= 0 || ix > c3.mxc || iy > c3.myc) {
        return false;
    }
    if (kgrpnt(ix, iy) <= 1) {
        return false;
    }
    if (ix == 1 || ix == c3.mxc || iy == 1 || iy == c3.myc) {
        return true;
    }
    return kgrpnt(ix - 1, iy) <= 1 || kgrpnt(ix + 1, iy) <= 1 || kgrpnt(ix, iy - 1) <= 1 ||
           kgrpnt(ix, iy + 1) <= 1;
}

}  // namespace barracuda::swan
