// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/for.hpp"

#include <array>
#include <cstddef>
#include <string>

#include "command/ocpmix.hpp"

namespace barracuda::swan {
namespace {

// FOR's error codes.
constexpr int ienunf = -1;  // no free unit number
constexpr int ieunbd = -2;  // unit number out of range
constexpr int ienodd = -3;  // no file name with iunit 0
constexpr int ieddnm = -4;  // another file name for the unit
constexpr int ieexst = -5;  // the old file does not exist
constexpr int ieopen = -6;  // the file or unit is open already

constexpr std::array<std::string_view, 4> fistat = {"OLD", "NEW", "SCRATCH", "UNKNOWN"};
constexpr std::array<std::string_view, 2> form = {"FORMATTED", "UNFORMATTED"};

}  // namespace

void for_(model::Modules& m, fortran::Io& io, int& iunit,
          fortran::Character<model::Ocpcomm2::lenfnm>& ddname, std::string_view sf, int& iostat) {
    static int ient = 0;
    // The unit number FOR gave out last.
    static int ifun = 0;
    strace(m, io, ient, "FOR");
    const auto& c2 = m.ocpcomm2;
    auto& c4 = m.ocpcomm4;

    fortran::Character<2> sf2;
    sf2 = sf;
    if (c4.itest >= 80) {
        io.write(c4.prtest, "(' Entry FOR: ', I3, 1X, A36, A2, I7)")
            << iunit << ddname << sf2 << iostat;
    }
    const fortran::Character<model::Ocpcomm2::lenfnm> ddname_l = ddname;
    const auto named = [&ddname] { return !fortran::equal(ddname.view(), ""); };
    // The OPEN statements, with IOSTAT=IOSTTM and ERR=999.
    const auto open = [&io](int unit, std::string_view file, int is, int ifo) {
        return io.open({.unit = unit,
                        .file = file,
                        .status = fistat.at(static_cast<std::size_t>(is - 1)),
                        .form = form.at(static_cast<std::size_t>(ifo - 1)),
                        .access = "SEQUENTIAL",
                        .handles = fortran::kIostat});
    };

    // Check the file qualifiers.
    if (iunit != 0 && (iunit < c4.iunmin || iunit > c4.iunmax)) {
        if (iostat > -2) {
            msgerr(m, io, 3, "Unit number out of range");
        }
        iostat = ieunbd;
        return;
    }
    const char s = sf2(1);
    const char f = sf2(2);
    const int is = fortran::index("ONSU", std::string_view(&s, 1));
    const int ifo = fortran::index("FU", std::string_view(&f, 1));
    // Every call passes a status of O, N or U and a form of F or U, so
    // SWAN's reports of wrong qualifiers and of a named scratch file are
    // left out.
    if (named()) {
        // The directory separator of the input file becomes the system's.
        for (int ii = 1; ii <= model::Ocpcomm2::lenfnm; ++ii) {
            if (ddname(ii) == c2.dirch1(1)) {
                ddname(ii) = c2.dirch2(1);
            }
        }
    }

    // INQUIRE with IOSTAT=IOSTTM: gfortran's cannot fail for a file name or
    // for a unit number in range, so SWAN's 'Inquire failed' branches are
    // dead and left out.
    int iosttm = 0;
    if (iunit == 0) {
        if (!named()) {
            if (iostat > -1) {
                msgerr(m, io, 3, "No filename given");
            }
            iostat = ienodd;
            return;
        }
        // Was the file opened already?
        const fortran::Inquiry inquiry = io.inquire_file(ddname.view());
        if (is == 1 && !inquiry.exist) {
            msgerr(m, io, 4,
                   "File cannot be opened/does not exist: " + std::string(ddname_l.view()));
            iostat = ieexst;
            return;
        }
        if (inquiry.opened) {
            if (iostat > -1) {
                msgerr(m, io, 2, "File is already opened: " + std::string(ddname_l.view()));
            }
            iostat = ieopen;
            iunit = inquiry.number;
            return;
        }
        // Assign a free unit number, but none from 411 to 417.
        do {
            ifun = ifun == 0 ? c4.funlo : ifun + 1;
        } while (ifun >= 411 && ifun <= 417);
        iunit = ifun;
        if (iunit > c4.funhi) {
            if (iostat > -2) {
                msgerr(m, io, 3, "All free units used");
            }
            iostat = ienunf;
        }
        iosttm = open(iunit, ddname.view(), is, ifo);
        if (iosttm != 0) {
            goto l999;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
    } else {
        const fortran::Inquiry inquiry = io.inquire_unit(iunit);
        // NAME= leaves FILTTM undefined for a scratch file, which SWAN then
        // compares; here it is blank.
        fortran::Character<model::Ocpcomm2::lenfnm> filttm;
        filttm = inquiry.named ? std::string_view(inquiry.name) : std::string_view();
        if (inquiry.opened) {
            if (iostat > -1) {
                msgerr(m, io, 1, "File is already opened, filename: " + std::string(filttm.view()));
            }
            if (!fortran::equal(filttm.view(), ddname.view()) &&
                !fortran::equal(filttm.view(), "")) {
                if (iostat > -2) {
                    io.write(c4.printf, "(A, I4, 6A)")
                        << " unit" << iunit << " filenames: " << filttm << " and: " << ddname;
                    msgerr(m, io, 2, "filename and unit number inconsistent");
                }
                iostat = ieddnm;
                // Close the old file and open the new one with the given
                // name. SWAN then copies a nonzero IOSTTM into IOSTAT, but
                // ERR= has left for 999 by then.
                io.close(iunit);
                iosttm = open(iunit, ddname.view(), is, ifo);
                if (iosttm != 0) {
                    goto l999;  // NOLINT(cppcoreguidelines-avoid-goto)
                }
                goto l80;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
            iostat = ieopen;
            return;
        }
        // An empty file name omits FILE=.
        iosttm = open(iunit, named() ? ddname.view() : std::string_view(), is, ifo);
        if (iosttm != 0) {
            goto l999;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
    }
    c4.hiopen = ifun;
l80:
    if (c4.itest >= 30) {
        io.write(c4.printf, "(' File opened: ', I6, 2X, A36, 2X, A2)") << iunit << ddname << sf2;
    }
    return;

l999:
    // The file cannot be opened.
    if (iostat > -2) {
        msgerr(m, io, 3, "File open failed, filename: " + std::string(ddname_l.view()));
        io.write(c4.printf, "(' File -> ', A36, 2X, ' IOSTAT=', I6, 4X, A2)")
            << ddname << iosttm << sf2;
    }
    iunit = -1;
    iostat = iosttm;
}

}  // namespace barracuda::swan
