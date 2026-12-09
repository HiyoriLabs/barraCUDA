// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/pvalid.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

bool pvalid(model::Modules& m, fortran::Io& io, int ix, int iy, const int* kgrpnt_) {
    static int ient = 0;
    strace(m, io, ient, "PVALID");
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});

    bool pvalid = true;
    if (ix < 1) {
        pvalid = false;
    }
    if (iy < 1) {
        pvalid = false;
    }
    if (ix > mxc) {
        pvalid = false;
    }
    if (iy > myc) {
        pvalid = false;
    }
    if (pvalid) {
        const int icgrd = kgrpnt(ix, iy);
        if (icgrd <= 1) {
            pvalid = false;
        }
    }
    return pvalid;
}

}  // namespace barracuda::swan
