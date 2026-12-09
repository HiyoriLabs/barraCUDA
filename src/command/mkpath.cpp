// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "command/mkpath.hpp"

#include <string>

#include "command/ocpmix.hpp"
#include "fortran/character.hpp"
#include "fortran/command_line.hpp"

namespace barracuda::swan {

void mkpath(model::Modules& m, fortran::Io& io, std::string_view path, int& ierr) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "MKPATH");
    }

    ierr = 0;
    int cstat = 0;
    int estat = 0;
    fortran::Character<100> cmsg;
    fortran::Character<140> msgstr;
    fortran::execute_command_line(io, "mkdir " + std::string(fortran::trim(path)), estat, cstat,
                                  cmsg.span());
    if (cstat > 0) {
        fortran::write_internal(msgstr.span(), "(A)")
            << "Command execution failed with error " + std::string(cmsg.trimmed());
        msgerr(m, io, 1, msgstr.trimmed());
        ierr = 1;
    } else if (cstat < 0) {
        msgerr(m, io, 2, " Command execution not supported");
        ierr = 2;
    } else if (estat != 0) {
        fortran::write_internal(msgstr.span(), "(A,I5)")
            << "Error while creating path " + std::string(fortran::trim(path)) +
                   " - exit status number is "
            << estat;
        msgerr(m, io, 2, msgstr.trimmed());
        ierr = 3;
    }
}

}  // namespace barracuda::swan
