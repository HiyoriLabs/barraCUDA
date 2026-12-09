// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "input/sredep.hpp"

#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "command/reparm.hpp"
#include "command/wrnkey.hpp"
#include "fortran/array.hpp"
#include "input/inar2d.hpp"
#include "service/swcopr.hpp"

namespace barracuda::swan {

void sredep(model::Modules& m, fortran::Io& io, int& lwindr, int lwindm, bool* logcom_) {
    static int ient = 0;
    strace(m, io, ient, "SREDEP");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& ga = m.m_genarr;
    const fortran::ArrayView<bool, 1> logcom(logcom_, {7});

    inkeyw(m, io, "REQ", " ");
    int igr1 = 0;
    int igr2 = 0;
    if (keywis(m, io, "BOT")) {
        igr1 = 1;
        logcom(3) = true;
    } else if (keywis(m, io, "CUR")) {
        igr1 = 2;
        igr2 = 3;
        c3.icur = 1;
    } else if (keywis(m, io, "FR")) {
        igr1 = 4;
        c2.varfr = true;
        c3.mcmvar = c3.mcmvar + 2;
        c3.jfrc2 = c3.mcmvar - 1;
        c3.jfrc3 = c3.mcmvar;
        c3.alocmp = true;
    } else if (keywis(m, io, "WI")) {
        lwindr = 2;
        c3.iwind = lwindm;
        igr1 = 5;
        igr2 = 6;
        c2.varwi = true;
    } else if (keywis(m, io, "WL")) {
        igr1 = 7;
        c2.varwlv = true;
    } else if (keywis(m, io, "COOR")) {
        igr1 = 8;
        igr2 = 9;
        logcom(4) = true;
        c2.mxg(igr1) = c3.mxc;
        c2.myg(igr1) = c3.myc;
        c2.mxg(igr2) = c3.mxc;
        c2.myg(igr2) = c3.myc;
    } else if (keywis(m, io, "ASTD")) {
        igr1 = 10;
        c2.varast = true;
        if (c3.jastd2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jastd2 = c3.mcmvar - 1;
            c3.jastd3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "NPLA")) {
        igr1 = 11;
        c2.varnpl = true;
        if (c3.jnpla2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jnpla2 = c3.mcmvar - 1;
            c3.jnpla3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "TURB")) {
        igr1 = 12;
        c2.vartur = true;
        if (c3.jturb2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jturb2 = c3.mcmvar - 1;
            c3.jturb3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "MUDL")) {
        igr1 = 13;
        c2.varmud = true;
        c3.imud = 1;
        if (c3.jmudl2 <= 1) {
            c3.mcmvar = c3.mcmvar + 3;
            c3.jmudl1 = c3.mcmvar - 2;
            c3.jmudl2 = c3.mcmvar - 1;
            c3.jmudl3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "AICE")) {
        igr1 = 14;
        c2.varaice = true;
        if (c3.jaice2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jaice2 = c3.mcmvar - 1;
            c3.jaice3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "HICE")) {
        igr1 = 15;
        c2.varhice = true;
        if (c3.jhice2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jhice2 = c3.mcmvar - 1;
            c3.jhice3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "HSS") || keywis(m, io, "IGHS")) {
        igr1 = 16;
        c2.varhss = true;
        if (c3.jhss2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jhss2 = c3.mcmvar - 1;
            c3.jhss3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "TSS") || keywis(m, io, "IGTM")) {
        igr1 = 17;
        c2.vartss = true;
        if (c3.jtss2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jtss2 = c3.mcmvar - 1;
            c3.jtss3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else if (keywis(m, io, "DSS") || keywis(m, io, "IGDIR")) {
        igr1 = 18;
        c2.vardss = true;
        if (c3.jdss2 <= 1) {
            c3.mcmvar = c3.mcmvar + 2;
            c3.jdss2 = c3.mcmvar - 1;
            c3.jdss3 = c3.mcmvar;
            c3.alocmp = true;
        }
    } else {
        wrnkey(m, io);
        // SWAN goes on with IGR1 undefined, as the index of the field
        // arrays; the port stops here.
        return;
    }

    inreal(m, io, "FAC", c2.iflfac(igr1), "STA", 1.F);
    bool vector = false;
    if (igr2 > 0) {
        vector = true;
        c2.iflfac(igr2) = c2.iflfac(igr1);
    } else {
        vector = false;
    }
    // REPARM sets NHEDC only for a file other than the one it read last;
    // SWAN then adds it undefined, the port zero.
    int nhedc = 0;
    reparm(m, io, c2.iflndf(igr1), c2.iflnds(igr1), c2.iflidl(igr1), c2.iflifm(igr1),
           c2.iflfrm(igr1).span(), c2.iflnhf(igr1), c2.ifldyn(igr1), c2.iflnhd(igr1), vector,
           nhedc);
    if (stpnow(m, io)) {
        return;
    }
    if (c4.itest >= 60) {
        io.write(c4.prtest, "(' Reading parameters: ', 5I4, A, /, 12X,I5,I5,I5,L2,I5)")
            << igr1 << c2.iflndf(igr1) << c2.iflnds(igr1) << c2.iflidl(igr1) << c2.iflifm(igr1)
            << c2.iflfrm(igr1) << c2.iflnhf(igr1) << c2.ifldyn(igr1) << c2.iflnhd(igr1) << vector
            << nhedc;
    }
    c2.iflnhd(igr1) = c2.iflnhd(igr1) + nhedc;
    if (igr2 > 0) {
        c2.iflndf(igr2) = c2.iflndf(igr1);
        c2.iflnds(igr2) = c2.iflnds(igr1);
        c2.iflidl(igr2) = c2.iflidl(igr1);
        c2.iflifm(igr2) = c2.iflifm(igr1);
        c2.iflfrm(igr2) = c2.iflfrm(igr1);
        c2.iflnhf(igr2) = c2.iflnhf(igr1);
        c2.iflnhd(igr2) = nhedc;
    }
    if (c2.leds(igr1) == 0 && igr1 != 8) {
        msgerr(m, io, 2, "Input grid not given");
        return;
    }
    if (igr1 == 1 && m.swangriddata.grid_generator == model::SwanGriddata::meth_adcirc) {
        msgerr(m, io, 1, "depth will be taken from grid file fort.14 ");
        c2.igtype(1) = 3;
        c2.leds(1) = 2;
        return;
    }

    // Copies the field just read into its array, allocating that on first
    // use.
    const auto store = [&](const fortran::Array<float, 1>& tarr, fortran::Array<float, 1>& field,
                           int n) {
        if (!field.allocated()) {
            field.allocate({n});
        }
        swcopr(m, io, tarr.data(), field.data(), n);
    };

    {
        const int n = c2.mxg(igr1) * c2.myg(igr1);
        fortran::Array<float, 1> tarr({n}, 0.F);
        inar2d(m, io, tarr.data(), c2.mxg(igr1), c2.myg(igr1), c2.iflndf(igr1), c2.iflnds(igr1),
               c2.iflifm(igr1), c2.iflfrm(igr1).view(), c2.iflidl(igr1), c2.iflfac(igr1),
               c2.iflnhd(igr1), c2.iflnhf(igr1));
        if (stpnow(m, io)) {
            return;
        }
        switch (igr1) {
            case 1:
                store(tarr, ga.depth, n);
                break;
            case 2:
                store(tarr, ga.uxb, n);
                break;
            case 4:
                store(tarr, ga.fric, n);
                break;
            case 5:
                store(tarr, ga.wxi, n);
                break;
            case 7:
                store(tarr, ga.wlevl, n);
                break;
            case 8:
                swcopr(m, io, tarr.data(), ga.xcgrid.data(), n);
                break;
            case 10:
                store(tarr, ga.astdf, n);
                break;
            case 11:
                store(tarr, ga.nplaf, n);
                break;
            case 12:
                store(tarr, ga.turbf, n);
                break;
            case 13:
                store(tarr, ga.mudlf, n);
                break;
            case 14:
                store(tarr, ga.aicef, n);
                break;
            case 15:
                store(tarr, ga.hicef, n);
                break;
            case 16:
                store(tarr, ga.hssf, n);
                break;
            case 17:
                store(tarr, ga.tssf, n);
                break;
            case 18:
                store(tarr, ga.dssf, n);
                break;
            default:
                break;
        }
    }
    if (igr2 > 0) {
        const int n = c2.mxg(igr2) * c2.myg(igr2);
        fortran::Array<float, 1> tarr({n}, 0.F);
        inar2d(m, io, tarr.data(), c2.mxg(igr2), c2.myg(igr2), c2.iflndf(igr2), c2.iflnds(igr2),
               c2.iflifm(igr2), c2.iflfrm(igr2).view(), c2.iflidl(igr2), c2.iflfac(igr2),
               c2.iflnhd(igr2), 0);
        if (stpnow(m, io)) {
            return;
        }
        if (igr2 == 3) {
            store(tarr, ga.uyb, n);
        } else if (igr2 == 6) {
            store(tarr, ga.wyi, n);
        } else if (igr2 == 9) {
            swcopr(m, io, tarr.data(), ga.ycgrid.data(), n);
        }
    }

    if (c2.ifldyn(igr1) == 1) {
        if (c3.nstatm == 0) {
            msgerr(m, io, 2, "nonstationary input field requires MODE NONSTAT");
        }
        c2.ifltim(igr1) = c2.iflbeg(igr1);
        if (igr2 > 0) {
            c2.ifltim(igr2) = c2.ifltim(igr1);
        }
    }
    c2.leds(igr1) = 2;
    if (vector) {
        c2.leds(igr2) = 2;
    }
}

}  // namespace barracuda::swan
