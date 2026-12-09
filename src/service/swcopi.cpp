// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/swcopi.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void swcopi(model::Modules& m, fortran::Io& io, const int* iarr1_, int* iarr2_, int length) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWCOPI");
    }
    const fortran::ArrayView<const int, 1> iarr1(iarr1_, {length});
    const fortran::ArrayView<int, 1> iarr2(iarr2_, {length});

    if (length <= 0) {
        msgerr(m, io, 3, "Array length should be positive");
    }

    for (int i = 1; i <= length; ++i) {
        iarr2(i) = iarr1(i);
    }
}

}  // namespace barracuda::swan
