// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/swcopr.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

void swcopr(model::Modules& m, fortran::Io& io, const float* arr1_, float* arr2_, int length) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWCOPR");
    }
    const fortran::ArrayView<const float, 1> arr1(arr1_, {length});
    const fortran::ArrayView<float, 1> arr2(arr2_, {length});

    if (length <= 0) {
        msgerr(m, io, 3, "Array length should be positive");
    }

    for (int i = 1; i <= length; ++i) {
        arr2(i) = arr1(i);
    }
}

}  // namespace barracuda::swan
