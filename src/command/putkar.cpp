// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/putkar.hpp"

#include <cstddef>

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void putkar(model::Modules& m, fortran::Io& io, std::span<char> ltext, char karr, int& jkar) {
    static int ient = 0;
    strace(m, io, ient, "PUTKAR");

    const auto len = static_cast<int>(ltext.size());
    if (jkar > len) {
        msgerr(m, io, 2, "PUTKAR, string too long");
    }
    // LTEXT(JKAR:JKAR) outside LTEXT is out of bounds, so its effect is
    // undefined; skip it.
    if (jkar >= 1 && jkar <= len) {
        ltext[static_cast<std::size_t>(jkar - 1)] = karr;
    }
    m.ocpcomm1.lencst = jkar;
    jkar = jkar + 1;
}

}  // namespace barracuda::swan
