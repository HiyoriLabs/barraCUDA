// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/keywis.hpp"

#include <cstddef>

#include "command/ocpmix.hpp"

namespace barracuda::swan {

bool keywis(model::Modules& m, fortran::Io& io, std::string_view string) {
    static int ient = 0;
    strace(m, io, ient, "KEYWIS");
    auto& c1 = m.ocpcomm1;

    if (c1.eltype == "USED") {
        return false;
    }
    const int lenss = static_cast<int>(string.size());
    for (int j = 1; j <= lenss; ++j) {
        // KEYWRD(J:J) past KEYWRD's 8 characters is out of bounds, so
        // undefined; SWAN never passes a longer string. Take a blank.
        const char kar1 = j <= 8 ? c1.keywrd(j) : ' ';
        const char kar2 = string[static_cast<std::size_t>(j - 1)];
        if (kar1 != kar2 && kar2 != ' ') {
            return false;
        }
    }
    if (c1.eltype == "KEY") {
        c1.eltype = "USED";
    }
    return true;
}

}  // namespace barracuda::swan
