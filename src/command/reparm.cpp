// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/reparm.hpp"

#include <algorithm>
#include <cstddef>
#include <string_view>

#include "command/for.hpp"
#include "command/incstr.hpp"
#include "command/inintg.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "command/wrnkey.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {
namespace {

// Fortran's assignment target = text: text, padded with blanks or truncated.
void assign(std::span<char> target, std::string_view text) {
    const std::size_t n = std::min(target.size(), text.size());
    std::copy_n(text.begin(), n, target.begin());
    std::fill(target.begin() + static_cast<std::ptrdiff_t>(n), target.end(), ' ');
}

}  // namespace

void reparm(model::Modules& m, fortran::Io& io, int& ndsl, int& ndsd, int& idla, int& idfm,
            std::span<char> rform, int& nhedf, int idyn, int& nhedt, bool logc, int& nhedc) {
    static int ient = 0;
    // The file REPARM read last.
    static fortran::Character<36> oldfil = "";
    strace(m, io, ient, "REPARM");
    auto& c2 = m.ocpcomm2;
    const auto& c4 = m.ocpcomm4;
    // SWAN passes IOSTAT to the first FOR undefined, which then decides
    // which of FOR's messages it prints; the port starts it at zero.
    int iostat = 0;

    inkeyw(m, io, "STA", "   ");
    if (keywis(m, io, "SERI")) {
        incstr(m, io, "FNAME", c2.filenm.span(), "REQ", " ");
        // Open the file of names and read the first.
        for_(m, io, ndsl, c2.filenm, "OF", iostat);
        if (stpnow(m, io)) {
            return;
        }
        io.read(ndsl, "(A36)") >> c2.filenm;
    } else {
        incstr(m, io, "FNAME", c2.filenm.span(), "REQ", " ");
    }

    bool bnew = false;
    if (!fortran::equal(c2.filenm.view(), oldfil.view())) {
        bnew = true;
        ndsd = 0;
        idla = 1;
        idfm = 0;
        assign(rform, " ");
        nhedf = 0;
        oldfil = c2.filenm.view();
    } else {
        bnew = false;
    }

    inkeyw(m, io, "STA", " ");
    if (bnew) {
        inintg(m, io, "IDLA", idla, "UNC", 1);
        inintg(m, io, "NHEDF", nhedf, "UNC", 0);
        nhedt = 0;
        if (idyn > 0) {
            inintg(m, io, "NHEDT", nhedt, "UNC", 0);
        }
        nhedc = 0;
        if (logc) {
            inintg(m, io, "NHEDVEC", nhedc, "UNC", 0);
        }
        inkeyw(m, io, "STA", "FREE");
        idfm = 2;
        if (keywis(m, io, "FRE")) {
            idfm = 0;
        } else if (keywis(m, io, "UNF")) {
            idfm = -1;
        } else if (keywis(m, io, "FOR")) {
            // A formatted read.
            inintg(m, io, "IDFM", idfm, "NSKP", 2);
            switch (idfm) {
                case 1:
                    assign(rform, "(10X,12F5.0)");
                    break;
                case 2:
                    incstr(m, io, "FORM", rform, "REQ", " ");
                    break;
                case 5:
                    assign(rform, "(16F5.0)");
                    break;
                case 6:
                    assign(rform, "(12F6.0)");
                    break;
                case 8:
                    assign(rform, "(10F8.0)");
                    break;
                default:
                    msgerr(m, io, 2, "illegal format number");
                    io.write(c4.printf, "(' -> ', I6)") << idfm;
            }
        } else {
            wrnkey(m, io);
            idfm = 0;
        }

        // Open the file.
        if (idfm != -1) {
            iostat = 0;
            for_(m, io, ndsd, c2.filenm, "OF", iostat);
            if (stpnow(m, io)) {
                return;
            }
            if (nhedf > 0) {
                io.write(c4.printf, "(A,A,A)")
                    << " **  Heading lines file " << c2.filenm.trimmed() << " **";
                fortran::Character<80> hedlin;
                for (int ih = 1; ih <= nhedf; ++ih) {
                    io.read(ndsd, "(A80)") >> hedlin;
                    io.write(c4.printf, "(A4,A80)") << " -> " << hedlin;
                }
            }
        } else {
            iostat = 0;
            for_(m, io, ndsd, c2.filenm, "OU", iostat);
            if (stpnow(m, io)) {
                return;
            }
            for (int ih = 1; ih <= nhedf; ++ih) {
                io.read_unformatted(ndsd);
            }
        }
    }
}

}  // namespace barracuda::swan
