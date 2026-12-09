// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/eqcstr.hpp"

#include <cstddef>

#include "command/ocpmix.hpp"
#include "command/upcase.hpp"

namespace barracuda::swan {

bool eqcstr(model::Modules& m, fortran::Io& io, std::string_view str1, std::string_view str2) {
    static int ient = 0;
    // SWAN traces EQCSTR under UPCASE's name.
    strace(m, io, ient, "UPCASE");

    const std::size_t llcc = str2.size();
    if (str1.size() < llcc) {
        return false;
    }
    for (std::size_t ic = 0; ic < llcc; ++ic) {
        char cc1 = str1[ic];
        upcase(m, io, {&cc1, 1});
        char cc2 = str2[ic];
        upcase(m, io, {&cc2, 1});
        if (cc1 != cc2) {
            return false;
        }
    }
    return true;
}

}  // namespace barracuda::swan
