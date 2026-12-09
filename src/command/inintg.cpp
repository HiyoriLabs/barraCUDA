// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/inintg.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

#include "command/leesel.hpp"
#include "command/ocpmix.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void inintg(model::Modules& m, fortran::Io& io, std::string_view naam, int& iv,
            std::string_view kont, int ista) {
    static int ient = 0;
    strace(m, io, ient, "ININTG");
    auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;

    c1.chgval = false;
    const fortran::Character<40> naam_l = naam;
    // ELTEXT(1:LENCST), the item read.
    const auto item = [&c1] {
        return c1.eltext.view().substr(0, static_cast<std::size_t>(std::max(c1.lencst, 0)));
    };
    const auto wrong = [&](std::string_view message) {
        msgerr(m, io, 2, message);
        io.write(c4.printf, "(' -> ',A8, '  item read=', A)") << naam << item();
        c1.eltype = "USED";
    };

    if (c1.eltype == "USED") {
        leesel(m, io);
    }
    if (c1.eltype == "EOR") {
        if (!fortran::equal(kont, "REP")) {  // 14
            goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        c1.eltype = "USED";
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "KEY") {
        // 16: naam=value.
        if (!fortran::equal(naam, c1.eltext.view().substr(0, naam.size()))) {
            goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        leesel(m, io);
        if (c1.eltype == "INT") {
            goto l12;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "EOF") {
        goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "EMPT") {
        c1.eltype = "USED";  // 18
        goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "ERR") {
        goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "CHAR" || c1.eltype == "OTHR" || c1.eltype == "REAL") {
        // 40
        if (fortran::equal(kont, "NSKP")) {
            goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        wrong("Wrong type of data for variable " + std::string(naam_l.view()));
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
l12:
    // The item is an integer.
    iv = c1.elint;
    if (iv != ista) {
        c1.chgval = true;
    }
    c1.eltype = "USED";
    goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
l20:
    // No value: kont decides.
    if (fortran::equal(kont, "REQ")) {
        goto l30;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (fortran::equal(kont, "REP")) {
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (fortran::equal(kont, "RQI")) {
        if (iv != ista) {  // 28
            goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        goto l30;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (fortran::equal(kont, "STA") || fortran::equal(kont, "NSKP")) {
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
l30:
    msgerr(m, io, 2, "No value for variable " + std::string(naam_l.view()));
    goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
l50:
    wrong("Read error with variable " + std::string(naam_l.view()));
l70:
    iv = ista;
l80:
    if (c4.itest >= 10) {
        io.write(c4.printf, "(1X,A8,'=',I6)") << naam << iv;
    }
}

}  // namespace barracuda::swan
