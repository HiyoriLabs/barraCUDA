// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpcre.ftn.

#include "command/indble.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

#include "command/leesel.hpp"
#include "command/ocpmix.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void indble(model::Modules& m, fortran::Io& io, std::string_view naam, double& r,
            std::string_view kont, double rsta) {
    static int ient = 0;
    strace(m, io, ient, "INDBLE");
    auto& c1 = m.ocpcomm1;
    const auto& c4 = m.ocpcomm4;

    c1.chgval = false;
    const fortran::Character<40> naam_l = naam;
    // Reports message with the item read, ELTEXT(1:LENCST).
    const auto report = [&](std::string_view message) {
        msgerr(m, io, 3, message);
        io.write(c4.printf, "(' -> ',A, '  item=', A)")
            << naam << c1.eltext.view().substr(0, static_cast<std::size_t>(std::max(c1.lencst, 0)));
    };
    const auto error = [&] {
        msgerr(m, io, 3, "Error subr. INREAL");
        io.write(c4.printf, "(1X,A,A)") << c1.eltype << kont;
    };
    // The value read, which changes the variable unless it equals rsta.
    const auto assign = [&](double value) {
        r = value;
        c1.eltype = "USED";
        if (!eqreal(m, io, static_cast<float>(r), static_cast<float>(rsta))) {
            c1.chgval = true;
        }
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
        if (c1.eltype != "REAL" && c1.eltype != "INT") {
            goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
    }
    if (c1.eltype == "REAL") {  // 12
        assign(c1.elreal);
        goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "INT") {  // 14
        assign(static_cast<double>(c1.elint));
        goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (c1.eltype == "EOR") {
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
    if (c1.eltype == "CHAR" || c1.eltype == "OTHR") {
        if (fortran::equal(kont, "NSKP")) {
            goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        report("Wrong type of data for variable " + std::string(naam_l.view()));
        c1.eltype = "USED";
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    // An unknown item: reported, then treated as no value.
    error();
l20:
    // No value: kont decides.
    if (fortran::equal(kont, "REQ")) {
        goto l30;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (fortran::equal(kont, "REP")) {
        goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    if (fortran::equal(kont, "RQI")) {
        if (!eqreal(m, io, static_cast<float>(r), static_cast<float>(rsta))) {  // 28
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
    report("No value for variable " + std::string(naam_l.view()));
    goto l70;  // NOLINT(cppcoreguidelines-avoid-goto)
l50:
    report("Read error with variable " + std::string(naam_l.view()));
    c1.eltype = "USED";
l70:
    r = rsta;
l80:
    if (c4.itest >= 10) {
        io.write(c4.printf, "(1X,A8,'=',D12.4)") << naam << r;
    }
}

}  // namespace barracuda::swan
