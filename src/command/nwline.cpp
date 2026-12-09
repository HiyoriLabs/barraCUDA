// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/nwline.hpp"

#include <string>

#include "command/leesel.hpp"
#include "command/ocpmix.hpp"

namespace barracuda::swan {

void nwline(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    strace(m, io, ient, "NWLINE");
    auto& c1 = m.ocpcomm1;
    auto& c2 = m.ocpcomm2;
    const auto& c4 = m.ocpcomm4;

    for (;;) {
        if (c1.eltype == "USED" || c1.eltype == "EOR") {  // 5
            leesel(m, io);
        }
        if (c1.eltype == "EOF") {
            if (c4.itest >= 10) {  // 90
                const fortran::Inquiry inquiry = io.inquire_unit(c4.inputf);
                if (inquiry.named) {
                    c2.filenm = inquiry.name;
                }
                io.write(c4.printf, "*") << (" end of input file " + std::string(c2.filenm.view()));
            }
            return;
        }
        if ((c1.eltype == "KEY" && c1.keywrd != "        ") || c1.eltype == "INT" ||
            c1.eltype == "REAL" || c1.eltype == "CHAR" || c1.karnr <= model::Ocpcomm1::lineln) {
            return;
        }
        // The end of the line is reached with no item left on it.
        io.write(c4.printf, "(A4)") << "    ";
        c1.karnr = 0;
        c1.kar = " ";
        c1.eltype = "USED";
    }
}

}  // namespace barracuda::swan
