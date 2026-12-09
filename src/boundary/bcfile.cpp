// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "boundary/bcfile.hpp"

#include <span>
#include <string>

#include "boundary/swbcpt.hpp"
#include "command/copych.hpp"
#include "command/eqcstr.hpp"
#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "service/refixy.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

void bcfile(model::Modules& m, fortran::Io& io, std::string_view /*fbcnam*/,
            std::string_view bctype, model::Bspcdat& bspfil, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, const int* xytst_, const int* kgrbnd_,
            bool& donall) {
    static int ient = 0;
    strace(m, io, ient, "BCFILE");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    const model::MParall& par = m.m_parall;
    auto& filenm = m.ocpcomm2.filenm;
    auto& bfiled = bspfil.bfiled;
    const bool nest = fortran::equal(bctype, "NEST");

    // SWAN leaves IOPTT undefined for a stationary file, NQUANT for one
    // without quantities, and all but NDSL and NDSD for a file of another
    // kind; the port starts them at zero and BTYPE blank.
    int istatf = 0;
    int ioptt = 0;
    int nbounc = 0;
    int nang = 0;
    int nfre = 0;
    int nhedf = 0;
    int nhedt = 0;
    int nheds = 0;
    int dorder = 0;
    int nquant = 0;
    int ierr = 0;
    fortran::Character<4> btype = "    ";
    fortran::Character<80> hedlin;

    const int ndsl = 0;
    int iipt2 = 0;
    int ndsd = 0;
    int iostat = 0;
    for_(m, io, ndsd, filenm, "OF", iostat);
    if (stpnow(m, io)) {
        return;
    }
    for (int i = 1; i <= 20; ++i) {
        bfiled(i) = 0;
    }
    const auto heading = [&] { io.read(ndsd, "(A)") >> hedlin; };
    const auto test_heading = [&] {
        if (c4.itest >= 60) {
            io.write(c4.prtest, "(' heading line: ', A)") << hedlin;
        }
    };
    heading();
    if (eqcstr(m, io, hedlin.view(), "TPAR")) {
        btype = "TPAR";
        istatf = 1;
        ioptt = 1;
        nbounc = 1;
        nang = 0;
        nfre = 0;
        nhedf = 0;
        nhedt = 0;
        nheds = 0;
        dorder = 0;
        bspfil.bspfrq.allocate({nfre});
        bspfil.bspdir.allocate({nang});
        if (c3.nstatm == 0) {
            msgerr(m, io, 3, "time information not allowed in stationary mode");
        }
        c3.nstatm = 1;
    } else if (eqcstr(m, io, hedlin.view(), "SWAN")) {
        nhedf = 0;
        // Label 10: comment lines are skipped.
        do {
            heading();
            test_heading();
        } while (hedlin(1) == m.ocpcomm1.comid(1) || hedlin(1) == '!');
        if (eqcstr(m, io, hedlin.view(), "TIME")) {
            if (c3.nstatm == 0) {
                msgerr(m, io, 3, "nonstationary boundary condition not allowed in stationary mode");
            }
            c3.nstatm = 1;
            istatf = 1;
            btype = "SWNT";
            io.read(ndsd, "*") >> ioptt;
            heading();
            test_heading();
            nhedf = 2;
            nhedt = 1;
        } else {
            istatf = 0;
            btype = "SWNS";
            nhedt = 0;
        }
        bool ccoord = true;
        if (eqcstr(m, io, hedlin.view(), "LOC")) {
            if (nest && m.swcomm4.kspher == 1) {
                msgerr(m, io, 3, "Boundary locations are Cartesian, while comp. is spherical");
            }
        } else if (eqcstr(m, io, hedlin.view(), "LONLAT")) {
            if (nest && m.swcomm4.kspher == 0) {
                msgerr(m, io, 3, "Boundary locations are spherical, while comp. is Cartesian");
            }
        } else {
            ccoord = false;
        }
        if (ccoord) {
            io.read(ndsd, "*") >> nbounc;
            for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
                ierr = 0;
                float xp = 0.F;
                float yp = 0.F;
                refixy(m, io, ndsd, xp, yp, ierr);
                if (c4.itest >= 80) {
                    io.write(c4.prtest, "*")
                        << " B. spectrum " << ibounc << xp + c2.xoffs << yp + c2.yoffs << ierr;
                }
                if (nest) {
                    float xp2 = xp;
                    float yp2 = yp;
                    const int nbgrpt_prev = c2.nbgrpt;
                    swbcpt(m, io, xcgrid_, ycgrid_, kgrpnt_, xytst_, kgrbnd_, xp2, yp2, ibounc,
                           nbounc, donall);
                    if (c2.nbgrpt != nbgrpt_prev) {
                        iipt2 = iipt2 + 1;
                    }
                }
            }
            swreduce(m, io, &iipt2, 1, par.swint, par.swmax);
            if (nest && iipt2 == 0 && par.iammaster) {
                msgerr(m, io, 2, "no grid points on nested boundary");
            }
            nhedf = (nhedf + 2) + nbounc;
            if (c4.itest >= 60) {
                io.write(c4.prtest, "(I6, ' boundary locations')") << nbounc;
            }
            heading();
            test_heading();
        } else {
            if (nest) {
                msgerr(m, io, 3, "this file is not a true nesting file");
            }
            nbounc = 1;
        }
        if (eqcstr(m, io, hedlin.substr(2, 5), "FREQ")) {
            io.read(ndsd, "*") >> nfre;
            bspfil.bspfrq.allocate({nfre});
            for (int ifre = 1; ifre <= nfre; ++ifre) {
                float freqhz = 0.F;
                io.read(ndsd, "*") >> freqhz;
                bspfil.bspfrq(ifre) = c3.pi2 * freqhz;
            }
            heading();
            test_heading();
            nhedf = (nhedf + 2) + nfre;
        } else {
            nfre = 0;
            if (nest) {
                msgerr(m, io, 3, "file is not a true nesting file");
            }
        }
        if (c4.itest >= 60) {
            io.write(c4.prtest, "(I6, ' boundary frequencies')") << nfre;
        }
        if (eqcstr(m, io, hedlin.substr(2, 4), "DIR")) {
            io.read(ndsd, "*") >> nang;
            bspfil.bspdir.allocate({nang});
            float dirrd1 = 0.F;
            for (int iang = 1; iang <= nang; ++iang) {
                float dirdeg = 0.F;
                io.read(ndsd, "*") >> dirdeg;
                if (eqcstr(m, io, hedlin.view(), "N")) {
                    dirdeg = (180.F + c3.dnorth) - dirdeg;
                }
                const float dirrad = (dirdeg * c3.pi) / 180.F;
                if (iang == 1) {
                    dirrd1 = dirrad;
                    dorder = 1;
                } else if (iang == 2) {
                    if (dirrad < dirrd1) {
                        dorder = -1;
                        bspfil.bspdir(nang) = dirrd1;
                    } else {
                        dorder = 1;
                    }
                    dirrd1 = dirrad;
                } else {
                    // DORDER.LT.0. compares in single precision.
                    if (static_cast<float>(dorder) < 0.F) {
                        if (dirrad > dirrd1) {
                            msgerr(m, io, 3, "spectral directions in file not in right order");
                        }
                    } else {
                        if (dirrad < dirrd1) {
                            msgerr(m, io, 3, "spectral directions in file not in right order");
                        }
                    }
                    dirrd1 = dirrad;
                }
                if (dorder < 0) {
                    bspfil.bspdir((nang + 1) - iang) = dirrad;
                } else {
                    bspfil.bspdir(iang) = dirrad;
                }
            }
            heading();
            test_heading();
            nhedf = (nhedf + 2) + nang;
            nheds = 1;
        } else {
            nang = 0;
            bspfil.bspdir.allocate({nang});
            nheds = 1;
            dorder = 0;
        }
        if (c4.itest >= 60) {
            io.write(c4.prtest, "(I6, ' boundary directions')") << nang;
        }
        if (eqcstr(m, io, hedlin.view(), "QUANT")) {
            io.read(ndsd, "*") >> nquant;
            if (!((nquant == 1 && nang > 0) || (nquant == 3 && nang == 0))) {
                msgerr(m, io, 2, "incompatible data on b.c. file");
                io.write(c4.printf, "(I3, ' quantities; ', I5, ' directions')") << nquant << nang;
            }
            for (int iquant = 1; iquant <= nquant; ++iquant) {
                heading();
                const auto is = [&](std::string_view name) {
                    return eqcstr(m, io, hedlin.view(), name);
                };
                const auto incorrect = [&] {
                    msgerr(m, io, 2,
                           "Incorrect quantity in b.c.file: " + std::string(hedlin.substr(1, 10)));
                };
                if (iquant == 1) {
                    if (is("ENDENS")) {
                        bfiled(17) = 1;
                    } else if (is("VADENS")) {
                        bfiled(17) = 2;
                    } else {
                        incorrect();
                        bfiled(17) = 2;
                    }
                } else if (iquant == 2) {
                    if (is("NDIR")) {
                        bfiled(18) = 2;
                    } else if (is("CDIR")) {
                        bfiled(18) = 1;
                    } else {
                        incorrect();
                        bfiled(18) = 1;
                    }
                } else if (iquant == 3) {
                    if (is("DSPRP") || is("POWER")) {
                        bfiled(19) = 2;
                    } else if (is("DSPR") || is("DEGR")) {
                        bfiled(19) = 1;
                    } else {
                        incorrect();
                        bfiled(19) = 1;
                    }
                }
                heading();
                if (iquant == 3 && is("DEGR")) {
                    if (bfiled(19) != 1) {
                        msgerr(m, io, 2, "incompatible options in boundary file");
                        bfiled(19) = 1;
                    }
                }
                if (iquant == 1) {
                    float excv = 0.F;
                    io.read(ndsd, "*") >> excv;
                    bfiled(11) = fortran::nint(excv);
                } else {
                    heading();
                }
            }
            nhedf = (nhedf + 2) + (3 * nquant);
        }
        if (c4.itest >= 60) {
            io.write(c4.prtest, "(I6, ' quantities')") << nquant;
        }
    } else {
        msgerr(m, io, 3, "unsupported boundary data file");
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
    copych(m, io, btype.span(), 'T', std::span<int>(&bfiled(7), 1), lenarr, ierr);
    bfiled(8) = nbounc;
    bfiled(9) = dorder;
    bfiled(10) = nang;
    bfiled(12) = nfre;
    bfiled(13) = 0;
    bfiled(14) = nhedf;
    bfiled(15) = nhedt;
    bfiled(16) = nheds;
    if (c4.itest >= 80) {
        fortran::Transfer write = io.write(c4.printf, "(' array BFILED: ', 2I4, 2(/,8I10))");
        write << c2.nbfils << c2.nbspec;
        for (int ii = 1; ii <= 16; ++ii) {
            write << bfiled(ii);
        }
    }
}

}  // namespace barracuda::swan
