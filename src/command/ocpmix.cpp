// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/ocpmix.hpp"

#include <cmath>
#include <limits>

#include "fortran/character.hpp"

namespace barracuda::swan {

void msgerr(model::Modules& m, fortran::Io& io, int lev, std::string_view string) {
    constexpr int ierr = 0;  // SWAN never assigns IERR.
    static int ierrf = 0;
    static fortran::Character<model::Ocpcomm2::lenfnm> errfnm = "Errfile";
    auto& c4 = m.ocpcomm4;

    fortran::Character<17> errm;
    if (lev > c4.leverr) {
        c4.leverr = lev;
    }
    if (lev == 0) {
        errm = "Message          ";
    } else if (lev == 1) {
        errm = "Warning          ";
    } else if (lev == 2) {
        errm = "Error            ";
    } else if (lev == 3) {
        errm = "Severe error     ";
    } else {
        errm = "Terminating error";
    }
    io.write(c4.printf, "(' ** ', A, ': ',A)") << errm << string;
    if (lev > c4.maxerr) {
        if (ierrf == 0) {
            if (ierr != 0) {
                return;
            }
            // Append the node number to the file name when computing in parallel.
            if (m.m_parall.parll) {
                const int ilpos = fortran::index(errfnm.view(), " ") - 1;
                fortran::write_internal(errfnm.span(ilpos + 1, ilpos + 4), "('-',I3.3)")
                    << m.m_parall.inode;
            }
            ierrf = 17;
            io.open({.unit = ierrf, .file = errfnm.view(), .form = "FORMATTED"});
        }
        io.write(ierrf, "(A, ': ',A)") << errm << string;
    }
}

int& detail::eqreal_entries() {
    static int ient = 0;
    return ient;
}

bool eqreal(model::Modules& m, fortran::Io& io, float real1, float real2) {
    strace(m, io, detail::eqreal_entries(), "EQREAL");
    return eqreal_values(real1, real2);
}

int& detail::stpnow_entries() {
    static int ient = 0;
    return ient;
}

bool stpnow(model::Modules& m, fortran::Io& io) {
    return stpnow_body(m, io);
}

void tabhed(model::Modules& m, fortran::Io& io, std::string_view prognm, int lpr) {
    const auto& c2 = m.ocpcomm2;
    io.write(lpr, "('1', A72, ' | ', A40)") << c2.projt1 << c2.inst;
    io.write(lpr, "(1X,  A72, ' | ', A, '  version: ', A)") << c2.projt2 << prognm << c2.vertxt;
    io.write(lpr, "(1X,  A72, ' | ', A16, 1X, A4)") << c2.projt3 << c2.projid << c2.projnr;
    io.write(lpr,
             "(' --------------------------------------------------',"
             "  '---------------------------------------------------------')");
}

}  // namespace barracuda::swan
