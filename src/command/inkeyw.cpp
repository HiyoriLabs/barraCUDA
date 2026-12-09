// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/inkeyw.hpp"

#include <string>

#include "command/leesel.hpp"
#include "command/ocpmix.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void inkeyw(model::Modules& m, fortran::Io& io, std::string_view kont, std::string_view csta) {
    static int ient = 0;
    strace(m, io, ient, "INKEYW");
    auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;

    // Whether to read a new item: not for a keyword that is waiting, nor for
    // anything else but the end of a command or a used item.
    bool read = c1.eltype == "EOR" || c1.eltype == "USED";
    if (c1.eltype == "KEY") {
        read = c1.keywrd == "        ";
    }
    if (c1.eltype != "KEY" || read) {
        for (;;) {
            if (read) {
                leesel(m, io);  // 510
            }
            read = true;
            if (c1.eltype == "KEY") {  // 520
                break;
            }
            if (fortran::equal(kont, "STA") || fortran::equal(kont, "NSKP")) {
                // KEYWRD = CSTA(1:8), or CSTA blank-padded when shorter.
                c1.keywrd = csta.substr(0, 8);
                break;
            }
            if (c1.eltype == "EOF") {
                c1.keywrd = "STOP";
                msgerr(m, io, 2, "STOP statement is missing");
                break;
            }
            if (c1.eltype == "EOR") {
                c1.keywrd = "        ";
                break;
            }
            if (c1.eltype == "INT" || c1.eltype == "REAL" || c1.eltype == "CHAR" ||
                c1.eltype == "OTHR") {
                msgerr(m, io, 2, "Data field skipped:" + std::string(c1.eltext.view()));
                continue;
            }
            if (c1.eltype == "EMPT") {
                msgerr(m, io, 2, "Empty data field skipped");
                continue;
            }
            msgerr(m, io, 3, "Error subr. INKEYW");
            break;
        }
    }
    if (c4.itest >= 10) {  // 900
        io.write(c4.printf, "(' KEYWORD: ',A8)") << c1.keywrd;
    }
}

}  // namespace barracuda::swan
