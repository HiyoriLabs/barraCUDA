// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/ignore.hpp"

#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void ignore(model::Modules& m, fortran::Io& io, std::string_view string) {
    static int ient = 0;
    strace(m, io, ient, "IGNORE");
    const auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;

    inkeyw(m, io, "STA", "XXXX");
    if (keywis(m, io, string)) {
        return;
    }
    if (keywis(m, io, "XXXX")) {
        return;
    }
    if (c4.itest >= 60) {
        io.write(c4.printf, "(' NOT IGNORED: ', A, 2X, A)") << c1.keywrd << c1.eltype;
    }
}

}  // namespace barracuda::swan
