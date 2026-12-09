// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/upcase.hpp"

#include <cstddef>
#include <string_view>

#include "command/ocpmix.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void upcase(model::Modules& m, fortran::Io& io, std::span<char> charst) {
    static int ient = 0;
    constexpr std::string_view abcup = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    constexpr std::string_view abclo = "abcdefghijklmnopqrstuvwxyz";
    strace(m, io, ient, "UPCASE");

    for (char& cc : charst) {
        const int kk = fortran::index(abclo, std::string_view(&cc, 1));
        if (kk != 0) {
            cc = abcup[static_cast<std::size_t>(kk - 1)];
        }
    }
}

}  // namespace barracuda::swan
