// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "boundary/bcww3n.hpp"

#include <span>

#include "boundary/swbcpt.hpp"
#include "command/copych.hpp"
#include "command/for.hpp"
#include "command/indble.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "command/wrnkey.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void bcww3n(model::Modules& m, fortran::Io& io, std::string_view /*fbcnam*/,
            std::string_view /*bctype*/, model::Bspcdat& bspfil, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, const int* xytst_, const int* kgrbnd_) {
    static int ient = 0;
    strace(m, io, ient, "BCWW3N");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    const model::Swcomm3& c3 = m.swcomm3;
    const model::Swcomm4& s4 = m.swcomm4;
    auto& filenm = m.ocpcomm2.filenm;
    auto& bfiled = bspfil.bfiled;

    fortran::Character<4> btype;
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "FRE")) {
        btype = "WW3F";
    } else if (keywis(m, io, "UNF")) {
        btype = "WW3U";
    } else {
        wrnkey(m, io);
        msgerr(m, io, 4,
               "The BOUndnest3 WW3 command requires UNFormatted or FREe as the first keyword.");
    }
    if (stpnow(m, io)) {
        return;
    }
    // After another keyword SWAN leaves DONALL undefined, false as
    // -finit-local-zero starts it.
    bool donall = false;
    inkeyw(m, io, "STA", "CLOS");
    if (keywis(m, io, "OPEN")) {
        donall = true;
    } else if (keywis(m, io, "CLOS")) {
        donall = false;
    } else {
        wrnkey(m, io);
    }
    if (stpnow(m, io)) {
        return;
    }
    const int ndsl = 0;
    const int istatf = 1;
    int nhedf = 0;
    int nhedt = 0;
    int nheds = 0;
    const int dorder = -1;
    const int ioptt = 1;
    int iipt2 = 0;
    int ndsd = 0;
    int iostat = 0;
    const bool free = btype == "WW3F";
    for_(m, io, ndsd, filenm, free ? "OF" : "OU", iostat);
    if (stpnow(m, io)) {
        return;
    }

    fortran::Character<21> hedlint;
    fortran::Character<30> gname;
    int nfre = 0;
    int nang = 0;
    int nbounc = 0;
    {
        fortran::Transfer read =
            free ? io.read(ndsd, "(1X,A21,1X,1X,3I6,1X,1X,A30,1X)") : io.read_unformatted(ndsd);
        read >> hedlint >> nfre >> nang >> nbounc >> gname;
    }
    if (!(hedlint == "WAVEWATCH III SPECTRA")) {
        msgerr(m, io, 3, "file is not a WW3 spectral file");
    }
    if (nbounc < 2) {
        msgerr(m, io, 3, "SWAN need at least 2 boundary points for nesting");
    }
    for (int i = 1; i <= 20; ++i) {
        bfiled(i) = 0;
    }

    // The frequencies in Hz.
    fortran::Array<float, 1> frq_array({nfre});
    fortran::Array<float, 1> dir_array({nang});
    {
        fortran::Transfer read = free ? io.read(ndsd, "(8E10.3)") : io.read_unformatted(ndsd);
        for (int ifre = 1; ifre <= nfre; ++ifre) {
            read >> frq_array(ifre);
        }
    }
    bspfil.bspfrq.allocate({nfre});
    for (int ifre = 1; ifre <= nfre; ++ifre) {
        bspfil.bspfrq(ifre) = (frq_array(ifre) * 2.F) * c3.pi;
    }
    if (c4.itest >= 60) {
        io.write(c4.prtest, "*") << " HEDLINT " << " NFRE " << " NANG " << " NBOUNC " << " GNAME";
        io.write(c4.prtest, "*") << hedlint << nfre << nang << nbounc << gname;
        io.write(c4.prtest, "*") << "Frequencies read from boundary file " << filenm;
        fortran::Transfer write = io.write(c4.prtest, "*");
        for (int ifre = 1; ifre <= nfre; ++ifre) {
            write << frq_array(ifre);
        }
    }

    // The directions, nautical in the file, made Cartesian and increasing.
    {
        fortran::Transfer read = free ? io.read(ndsd, "(7E11.3)") : io.read_unformatted(ndsd);
        for (int iang = 1; iang <= nang; ++iang) {
            read >> dir_array(iang);
        }
    }
    for (int iang = 1; iang <= nang; ++iang) {
        dir_array(iang) = ((c3.pi * c3.dnorth) / 180.F) - dir_array(iang);
    }
    bspfil.bspdir.allocate({nang});
    float dirrd1 = 0.F;
    for (int iang = 1; iang <= nang; ++iang) {
        if (iang == 1) {
            bspfil.bspdir(1) = dir_array(iang);
        } else if (dir_array(iang) < dirrd1) {
            bspfil.bspdir(iang) = (2.F * c3.pi) + dir_array(iang);
        } else {
            bspfil.bspdir(iang) = dir_array(iang);
        }
        dirrd1 = bspfil.bspdir(iang);
    }
    if (c4.itest >= 60) {
        io.write(c4.prtest, "*") << "Directions read from boundary file " << filenm;
        fortran::Transfer write = io.write(c4.prtest, "(7E11.3)");
        for (int iang = 1; iang <= nang; ++iang) {
            write << dir_array(iang);
        }
    }

    int wwdate = 0;
    int wwtime = 0;
    if (free) {
        io.read(ndsd, "(I8.8,I7.6)") >> wwdate >> wwtime;
    } else {
        io.read_unformatted(ndsd) >> wwdate >> wwtime;
    }

    // Each location, whose spectrum only RBFILE reads, and the boundary
    // points from the last location to it.
    double xlon0 = 0.;
    double xlat0 = 0.;
    float dum_a = 0.F;
    for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
        const int ierr = 0;
        fortran::Character<10> ptnme;
        float xlat = 0.F;
        float xlon = 0.F;
        {
            fortran::Transfer read = free ? io.read(ndsd, "(1X,A10,1X,2F7.2,F10.1,2(F7.2,F6.1))")
                                          : io.read_unformatted(ndsd);
            read >> ptnme >> xlat >> xlon >> dum_a >> dum_a >> dum_a >> dum_a >> dum_a;
        }
        {
            fortran::Transfer read = free ? io.read(ndsd, "(7E11.3)") : io.read_unformatted(ndsd);
            for (int ii = 1; ii <= nfre * nang; ++ii) {
                read >> dum_a;
            }
        }
        if (c4.itest >= 80) {
            io.write(c4.prtest, "*") << " B. spectrum WW3 " << ibounc << xlon << xlat << ierr;
        }
        float xp2 = 0.F;
        float yp2 = 0.F;
        if (s4.kspher == 0) {
            if (ibounc == 1) {
                indble(m, io, "XGC", xlon0, "REQ", -999.);
                indble(m, io, "YGC", xlat0, "REQ", -999.);
                if (xlon0 < -900.) {
                    xlon0 = static_cast<double>((c2.xoffs - c3.xpc) / s4.lendeg);
                    xlat0 = static_cast<double>((c2.yoffs - c3.ypc) / s4.lendeg);
                }
            }
            const auto lendeg = static_cast<double>(s4.lendeg);
            xp2 = static_cast<float>(
                static_cast<double>(c3.xpc) +
                ((lendeg * math::cos((static_cast<double>(c3.pi) * xlat0) / 180.)) *
                 (static_cast<double>(xlon) - xlon0)));
            yp2 = static_cast<float>(static_cast<double>(c3.ypc) +
                                     (lendeg * (static_cast<double>(xlat) - xlat0)));
        } else {
            xp2 = xlon - c2.xoffs;
            yp2 = xlat - c2.yoffs;
        }
        const int nbgrpt_prev = c2.nbgrpt;
        swbcpt(m, io, xcgrid_, ycgrid_, kgrpnt_, xytst_, kgrbnd_, xp2, yp2, ibounc, nbounc, donall);
        if (c2.nbgrpt != nbgrpt_prev) {
            iipt2 = iipt2 + 1;
        }
    }
    if (iipt2 == 0) {
        msgerr(m, io, 2, "no grid points on nested boundary");
    }
    if (c4.itest >= 60) {
        io.write(c4.prtest, "(I6, ' boundary locations')") << nbounc;
    }

    bfiled(17) = 1;
    if (free) {
        nhedf = ((nhedf + fortran::ceiling(static_cast<float>(nfre) / 8.F)) +
                 fortran::ceiling(static_cast<float>(nang) / 7.F)) +
                1;
        nheds = 2;
    } else {
        nhedf = 3;
        nhedt = 0;
        nheds = 1;
    }
    bspfil.bsploc.allocate({nbounc});
    for (int ibc = 1; ibc <= nbounc; ++ibc) {
        bspfil.bsploc(ibc) = c2.nbspec + ibc;
    }
    c2.nbspec = c2.nbspec + nbounc;
    bfiled(1) = istatf;
    bfiled(2) = -999999999;
    bfiled(3) = -999999999;
    bfiled(4) = ndsl;
    bfiled(5) = ndsd;
    bfiled(6) = ioptt;
    int lenarr = 1;
    int ierr = 0;
    copych(m, io, btype.span(), 'T', std::span<int>(&bfiled(7), 1), lenarr, ierr);
    bfiled(8) = nbounc;
    bfiled(9) = dorder;
    bfiled(10) = nang;
    bfiled(11) = 0;
    bfiled(12) = nfre;
    bfiled(13) = 0;
    bfiled(14) = nhedf;
    bfiled(15) = nhedt;
    bfiled(16) = nheds;
    bfiled(17) = 3;
    if (c4.itest >= 80) {
        fortran::Transfer write = io.write(c4.printf, "(' array BFILED: ', 2I4, 2(/,8I10))");
        write << c2.nbfils << c2.nbspec;
        for (int ii = 1; ii <= 16; ++ii) {
            write << bfiled(ii);
        }
    }

    // Back to the start of the data, past an unformatted file's heading.
    io.rewind(ndsd);
    if (btype == "WW3U") {
        for (int ihd = 1; ihd <= bfiled(14); ++ihd) {
            io.read_unformatted(ndsd);
        }
    }
}

}  // namespace barracuda::swan
