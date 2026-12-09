// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/getkar.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void getkar(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    strace(m, io, ient, "GETKAR");
    auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;

    bool end_of_file = false;
    if (c1.karnr == 0) {
        auto read = io.read(c4.inputf, "(A)", fortran::Handles{.end = true});
        read >> c1.kaart;
        end_of_file = read.finish() == fortran::kIostatEnd;
        if (!end_of_file) {
            if (c4.itest >= -10) {
                io.write(c4.printf, "(1X,A)") << c1.kaart.trimmed();
            }
            c1.karnr = 1;
        }
    }
    if (end_of_file) {
        c1.eltype = "EOF";
        c1.kar = "@";
    } else if (c1.karnr > model::Ocpcomm1::lineln) {
        c1.kar = ";";
    } else {
        c1.kar(1) = c1.kaart(c1.karnr);
        c1.karnr = c1.karnr + 1;
    }
    if (c4.itest >= 320) {
        io.write(c4.printf, "(' Test GETKAR', 2X, A4, 2X, A1, I4)")
            << c1.eltype << c1.kar << c1.karnr;
    }
}

}  // namespace barracuda::swan
