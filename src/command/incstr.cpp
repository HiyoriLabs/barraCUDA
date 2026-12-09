// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/incstr.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

#include "command/leesel.hpp"
#include "command/ocpmix.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {
namespace {

// Fortran's assignment target = text: text, padded with blanks or truncated
// to the length of target.
void assign(std::span<char> target, std::string_view text) {
    const std::size_t n = std::min(target.size(), text.size());
    std::copy_n(text.begin(), n, target.begin());
    std::fill(target.begin() + static_cast<std::ptrdiff_t>(n), target.end(), ' ');
}

}  // namespace

void incstr(model::Modules& m, fortran::Io& io, std::string_view naam, std::span<char> c,
            std::string_view kont, std::string_view csta) {
    static int ient = 0;
    strace(m, io, ient, "INCSTR");
    auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;

    c1.chgval = false;
    const fortran::Character<40> naam_l = naam;
    const std::size_t lenw = c.size();
    const std::string_view value(c.data(), c.size());
    // ELTEXT(1:LENCST), the item read.
    const auto item = [&c1] {
        return c1.eltext.view().substr(0, static_cast<std::size_t>(std::max(c1.lencst, 0)));
    };
    const auto wrong = [&](std::string_view message) {
        msgerr(m, io, 3, message);
        io.write(c4.printf, "(' -> ',A8)") << naam << item();
        c1.eltype = "USED";
    };
    const auto error = [&] {
        msgerr(m, io, 3, "Error subr. INCSTR");
        io.write(c4.printf, "(1X,A,1X,A)") << c1.eltype << kont;
    };

    if (c1.eltype == "USED") {
        leesel(m, io);
    }
    if (c1.eltype == "KEY") {
        // naam=value.
        if (!fortran::equal(naam, c1.eltext.view().substr(0, naam.size()))) {
            goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        c1.eltype = "USED";
        leesel(m, io);
        if (c1.eltype != "CHAR") {
            goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
    }
    if (c1.eltype == "CHAR") {  // 12
        if (static_cast<std::size_t>(std::max(c1.lencst, 0)) > lenw) {
            msgerr(m, io, 2, "too long string given for: " + std::string(naam_l.view()));
            io.write(c4.printf, "(' name=', A, ' string=', A)") << naam << item();
        }
        // C = ELTEXT(1:LENW). Beyond ELTEXT, which SWAN would read past, c
        // gets blanks.
        assign(c, c1.eltext.view().substr(0, lenw));
        if (!fortran::equal(value, csta)) {
            c1.chgval = true;
        }
        c1.eltype = "USED";
        goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "EOR") {
        // The end of a repeat group: the default.
        if (!fortran::equal(kont, "REP")) {
            goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        c1.eltype = "USED";
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "EOF") {
        goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "EMPT") {
        c1.eltype = "USED";
        goto l20;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "ERR") {
        goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "INT" || c1.eltype == "REAL" || c1.eltype == "OTHR") {
        // 40
        if (fortran::equal(kont, "NSKP")) {
            goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        wrong("Wrong type of data for variable " + std::string(naam_l.view()));
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    error();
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
        // 28: C(1:LENW) against CSTA(1:LENW). When csta is shorter, SWAN
        // reads past its end; the port pads it with blanks.
        if (!fortran::equal(value, csta.substr(0, lenw))) {
            goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        goto l30;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (fortran::equal(kont, "STA") || fortran::equal(kont, "NSKP")) {
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // UNC: every call passes one of these KONT values, so SWAN's report of
    // another is left out.
    goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
l30:
    msgerr(m, io, 3, "No value for variable " + std::string(naam_l.view()));
    goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
l50:
    wrong("Read error with variable " + std::string(naam_l.view()));
l70:
    // The default, padded with blanks or truncated to c.
    assign(c, csta);
    c1.lencst = static_cast<int>(std::min(csta.size(), lenw));
l80:
    if (c4.itest >= 10) {
        io.write(c4.printf, "(1X, A, ' = ', A, 4X, 'length:', I3)")
            << naam.substr(0, naam.find_last_not_of(' ') + 1) << value << c1.lencst;
    }
}

}  // namespace barracuda::swan
