// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpids.ftn.

#include "command/ocpini.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>

#include "command/dttist.hpp"
#include "command/ocdtim.hpp"
#include "command/ocpmix.hpp"
#include "command/rdinit.hpp"
#include "command/swsync.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/txpbla.hpp"

namespace barracuda::swan {
namespace {

// READ (11, format, ERR=930, END=930) target: whether it read target.
template <typename T>
bool read_init(fortran::Io& io, std::string_view format, T& target) {
    auto in = io.read(11, format, {.end = true, .error = true});
    in >> target;
    return in.finish() == 0;
}

// READ (11, 145, ERR=150, END=150) IW, TXT and the speed of processor J
// that it gives, IWEIG(J) = IW: whether it read the line.
bool read_speed(model::Modules& m, fortran::Io& io) {
    auto& par = m.m_parall;
    int iw = 0;
    fortran::Character<120> txt;
    auto in = io.read(11, "(I5,A)", {.end = true, .error = true});
    in >> iw >> txt;
    if (in.finish() != 0) {
        return false;
    }
    int if_ = 0;
    int il = 0;
    txpbla(txt.view(), if_, il);
    // The digits of the processor number. SWAN runs past NUMM(10) with
    // more digits, which is undefined; so is IWEIG(J) for such a J, and the
    // port drops the speed.
    std::array<int, 10> numm{};
    int ipos = 0;
    for (int ii = if_; ii <= il; ++ii) {
        const int k = static_cast<unsigned char>(txt(ii));
        if (k >= 48 && k <= 57) {
            ++ipos;
            if (ipos > static_cast<int>(numm.size())) {
                return true;
            }
            numm[static_cast<std::size_t>(ipos - 1)] = k - 48;
        }
    }
    // Ten digits can overflow J in SWAN; the port's J does not.
    long long j = 0;
    for (int ii = 1; ii <= ipos; ++ii) {
        j += numm[static_cast<std::size_t>(ii - 1)] *
             static_cast<long long>(fortran::powi(10, ipos - ii));
    }
    // IWEIG(J) outside 1..NPROC is undefined too.
    if (j >= 1 && j <= par.iweig.ubound()) {
        par.iweig(static_cast<int>(j)) = iw;
    }
    return true;
}

// READ (11, *, ERR=930, END=930) (PLPARM(II),II=1,NPLP): whether it read
// them. More than ten values run past PLPARM(10), which is undefined; the
// port reads them all into the last.
bool read_plot_parameters(fortran::Io& io, int nplp) {
    std::array<float, 10> plparm{};
    auto in = io.read(11, "*", {.end = true, .error = true});
    for (int ii = 1; ii <= nplp; ++ii) {
        in >> plparm[static_cast<std::size_t>(std::min(ii, 10) - 1)];
    }
    return in.finish() == 0;
}

}  // namespace

void ocpini(model::Modules& m, fortran::Io& io, const Clock& clock, std::string_view inifil,
            bool lread, int& inerr) {
    auto& c1 = m.ocpcomm1;
    auto& c2 = m.ocpcomm2;
    auto& c4 = m.ocpcomm4;
    auto& par = m.m_parall;
    // SWAN's DATA keeps PRCTIM from call to call.
    static std::array<int, 6> prctim{};
    constexpr int iniver = 4;
    fortran::Character<40> inpfil;
    fortran::Character<40> outfil;
    fortran::Character<40> tstfil;
    // The labels 920, 930, 935 and 950.
    const auto fail = [&](int code, std::string_view message) {
        inerr = code;
        if (par.iammaster) {
            // WRITE(*,*) writes to unit 6.
            io.write(6, "*") << message;
        }
    };

    int inivef = -1;
    inerr = 0;
    if (par.parll) {
        if (!par.iweig.allocated()) {
            par.iweig.allocate({par.nproc});
        }
        par.iweig.fill(100);
    }
    if (io.inquire_file(inifil).exist) {
        if (io.open({.unit = 11, .file = inifil, .status = "OLD", .handles = {.error = true}}) !=
            0) {
            fail(950, "Error opening initialisation file ");
            return;
        }
        if (!read_init(io, "*", inivef)) {
            fail(930, "Error reading initialisation file ");
            return;
        }
        if (inivef > iniver || inivef <= 0) {
            fail(935, "Incorrect version of initialisation file ");
            return;
        }
        bool ok = read_init(io, "(A40)", c2.inst) && read_init(io, "*", c4.inputf) &&
                  read_init(io, "(A40)", inpfil) && read_init(io, "*", c4.printf) &&
                  read_init(io, "(A40)", outfil) && read_init(io, "*", c4.prtest) &&
                  read_init(io, "(A40)", tstfil) && read_init(io, "*", c4.screen) &&
                  read_init(io, "*", c4.iunmax) && read_init(io, "(A1)", c1.comid) &&
                  read_init(io, "(A1)", c1.tabc);
        if (ok && inivef >= 2) {
            ok = read_init(io, "(A1)", c2.dirch1) && read_init(io, "(A1)", c2.dirch2);
        } else if (ok) {
            c2.dirch1 = "\\";
            c2.dirch2 = "/";
        }
        if (ok && inivef < 3) {
            // The plot options of older versions, which SWAN no longer uses.
            fortran::Character<4> pltopt;
            int nplp = 0;
            int pfropt = 0;
            ok = read_init(io, "(A4)", pltopt) && read_init(io, "*", nplp) &&
                 read_plot_parameters(io, nplp) && read_init(io, "*", pfropt);
        }
        if (!ok || !read_init(io, "*", c4.itmopt)) {
            fail(930, "Error reading initialisation file ");
            return;
        }
        if (inivef > 3 && par.parll) {
            for (int jj = 1; jj <= par.nproc; ++jj) {
                if (!read_speed(m, io)) {
                    break;
                }
            }
        }
        io.close(11);
    } else {
        c4.inputf = 3;
        inpfil = "INPUT";
        c4.printf = 4;
        outfil = "PRINT";
        c4.prtest = c4.printf;
        tstfil = "    ";
        c4.screen = 6;
        c4.iunmax = 99999;
        c1.tabc = "\t";
        c1.comid = "$";
        c2.dirch1 = "\\";
        c2.dirch2 = "/";
        c2.inst = "Delft University of Technology";
        c4.itmopt = 1;
    }
    const fortran::Character<40> inpfo = inpfil;
    const fortran::Character<40> outfo = outfil;
    const fortran::Character<40> tstfo = tstfil;
    if (par.parll) {
        // Each process gets its own print and test file, the name followed
        // by -<INODE>. A first blank in the last three positions runs past
        // the name, which is undefined; the port leaves the name.
        int ilpos = fortran::index(outfil.view(), " ") - 1;
        if (ilpos <= 0) {
            fail(920, "Cannot open PRINT file ");
            return;
        }
        if (ilpos + 4 <= static_cast<int>(outfil.len())) {
            fortran::write_internal(outfil.span(ilpos + 1, ilpos + 4), "('-',I3.3)") << par.inode;
        }
        ilpos = fortran::index(tstfil.view(), " ") - 1;
        if (ilpos > 0 && ilpos + 4 <= static_cast<int>(tstfil.len())) {
            fortran::write_internal(tstfil.span(ilpos + 1, ilpos + 4), "('-',I3.3)") << par.inode;
        }
        swsync(m, io);
        if (stpnow(m, io)) {
            return;
        }
    }
    if (inivef < iniver && par.iammaster) {
        if (io.open({.unit = 12,
                     .file = inifil,
                     .status = "UNKNOWN",
                     .form = "FORMATTED",
                     .handles = {.error = true}}) != 0) {
            fail(950, "Error opening initialisation file ");
            return;
        }
        constexpr std::string_view number = "(I5, T41, A)";
        constexpr std::string_view name = "(A40, A)";
        constexpr std::string_view character = "(A1, T41, A)";
        io.write(12, number) << iniver << "version of initialisation file";
        io.write(12, name) << c2.inst << "name of institute";
        io.write(12, number) << c4.inputf << "command file ref. number";
        io.write(12, name) << inpfo << "command file name";
        io.write(12, number) << c4.printf << "print file ref. number";
        io.write(12, name) << outfo << "print file name";
        io.write(12, number) << c4.prtest << "test file ref. number";
        io.write(12, name) << tstfo << "test file name";
        io.write(12, number) << c4.screen << "screen ref. number";
        io.write(12, number) << c4.iunmax << "highest file ref. number";
        io.write(12, character) << c1.comid << "comment identifier";
        io.write(12, character) << c1.tabc << "TAB character";
        io.write(12, character) << c2.dirch1 << "dir sep char in input file";
        io.write(12, character) << c2.dirch2 << "dir sep char replacing previous one";
        io.write(12, number) << c4.itmopt << "default time coding option";
        if (par.parll) {
            for (int ii = 1; ii <= par.nproc; ++ii) {
                io.write(12, "(I5, T41, A19, I3)") << par.iweig(ii) << "speed of processor " << ii;
            }
        }
        io.close(12);
    }
    c4.iunmin = 0;
    c4.funlo = 21;
    c4.funhi = c4.iunmax;
    ocdtim(m, io, clock, prctim);
    if (!(outfil == "    ")) {
        if (io.open({.unit = c4.printf,
                     .file = outfil.view(),
                     .status = "UNKNOWN",
                     .form = "FORMATTED",
                     .handles = {.error = true}}) != 0) {
            fail(920, "Cannot open PRINT file ");
            return;
        }
        fortran::Character<24> timstr;
        dttist(m, io, c4.itmopt, timstr, prctim);
        io.write(c4.printf, "('1',//,20X, 'Execution started at ',A, //)") << timstr;
    }
    if (c4.prtest != c4.printf) {
        if (io.open({.unit = c4.prtest, .file = tstfil.view(), .handles = {.error = true}}) != 0) {
            msgerr(m, io, 4, "Cannot open test file: " + tstfil.str());
            return;
        }
    }
    if (c4.screen != 6) {
        const fortran::Character<model::Ocpcomm2::lenfnm> scrfil = "screen";
        if (io.open({.unit = c4.screen, .file = scrfil.view(), .handles = {.error = true}}) != 0) {
            msgerr(m, io, 4, "Error opening output file: screen");
            return;
        }
    }
    if (lread) {
        if (!(inpfil == "    ")) {
            if (io.open({.unit = c4.inputf,
                         .file = inpfil.view(),
                         .status = "OLD",
                         .handles = {.error = true}}) != 0) {
                msgerr(m, io, 4, "Input file missing");
                return;
            }
        }
        rdinit(m, io);
    }
}

}  // namespace barracuda::swan
