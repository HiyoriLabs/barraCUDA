// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swtabp.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/unported.hpp"
#include "mathlib/math.hpp"
#include "output/substring.hpp"

namespace barracuda::swan {

void swtabp(model::Modules& m, fortran::Io& io, std::string_view rtype, int* oqi_,
            const int* ivtyp_, std::string_view psname, int mip, const int* voqr_,
            const float* voq_, const int* ionod_) {
    constexpr int mxoutl = 720;
    constexpr std::string_view fmt102 = "(A, T41, A)";
    constexpr std::string_view fmt103 = "(I6, T41, A)";
    constexpr std::string_view fmt104 = "(E14.4, T41, A)";
    static fortran::Character<8> crform = "(2F14.4)";
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWTABP");
    }
    const auto& c1 = m.swcomm1;
    const auto& c2 = m.ocpcomm2;
    auto& od = m.outp_data;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<int, 1> oqi(oqi_, {4});
    const fortran::ArrayView<const int, 1> ivtyp(ivtyp_, {oqi(3)});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<const float, 2> voq(voq_, {mip, assumed});
    const fortran::ArrayView<const int, 1> ionod(ionod_, {assumed});
    fortran::Character<15> fstr;
    fortran::Character<mxoutl> outlin;

    int nref = oqi(1);
    const int nvar = oqi(3);
    if (nref == 0 || nref == m.ocpcomm4.printf) {
        if (nref == 0) {
            m.ocpcomm2.filenm = od.outp_files(oqi(2));
            int iostat = -1;
#ifdef BARRACUDA_NETCDF
            if (rtype == "TABC") {
                // INQUIRE (FILE=FILENM, EXIST=EXIST), CALL FOR (NREF,
                // TRIM(FILENM)//'.dum', 'UF', IOSTAT) to take a unit, and
                // CALL swn_outnc_openblockfile
                fortran::unported("swn_outnc_openblockfile");
            }
#endif
            for_(m, io, nref, m.ocpcomm2.filenm, "UF", iostat);
            if (stpnow(m, io)) {
                return;
            }
            oqi(1) = nref;
            od.outp_files(oqi(2)) = m.ocpcomm2.filenm;
        }
        if (rtype != "TABD") {
            outlin = "    ";
            if (rtype == "TABP" || rtype == "TABI") {
                io.write(nref, "(A)") << od.out_comment;
                io.write(nref, "(A)") << od.out_comment;
                io.write(nref, "(A1, ' Run:', A4,'  Table:',A8, 10X, 'SWAN version:', A)")
                    << od.out_comment << c2.projnr << psname << c2.vertxt.trimmed();
                io.write(nref, "(A)") << od.out_comment;
                int linkar = 0;
                // The first column: the comment sign, and room for the
                // point numbers of TABI.
                const auto first_column = [&] {
                    if (rtype == "TABI") {
                        assign(outlin.span(1, 12),
                               std::string(od.out_comment.view()) + "           ");
                        linkar = 12;
                    } else {
                        assign(outlin.span(1, 3), od.out_comment.view());
                        linkar = 4;
                    }
                };
                first_column();
                for (int jvar = 1; jvar <= nvar; ++jvar) {
                    const int ivtype = ivtyp(jvar);
                    int lfield = 0;
                    if (ivtype == 40) {
                        lfield = 18;
                    } else {
                        lfield = 13;
                    }
                    if (c1.ovsvty(ivtype) <= 2) {
                        assign(outlin.span(linkar, linkar + lfield),
                               "     " + c1.ovsnam(ivtype).str() + "              ");
                    } else {
                        assign(outlin.span(linkar, linkar + lfield),
                               "   X-" + c1.ovsnam(ivtype).str() + "              ");
                        linkar = linkar + lfield + 1;
                        assign(outlin.span(linkar, linkar + lfield),
                               "   Y-" + c1.ovsnam(ivtype).str() + "              ");
                    }
                    linkar = linkar + lfield + 1;
                }
                io.write(nref, "(A)") << outlin.substr(1, linkar - 1);
                outlin = "    ";
                first_column();
                for (int jvar = 1; jvar <= nvar; ++jvar) {
                    const int ivtype = ivtyp(jvar);
                    int lfield = 0;
                    if (ivtype == 40) {
                        lfield = 18;
                    } else {
                        lfield = 13;
                    }
                    // The unit up to its last nonblank, or one blank.
                    const int lstr = std::max(c1.ovunit(ivtype).len_trim(), 1);
                    const std::string unit =
                        "     [" + std::string(c1.ovunit(ivtype).substr(1, lstr)) + "]            ";
                    assign(outlin.span(linkar, linkar + lfield), unit);
                    if (c1.ovsvty(ivtype) > 2) {
                        linkar = linkar + lfield + 1;
                        assign(outlin.span(linkar, linkar + lfield), unit);
                    }
                    linkar = linkar + lfield + 1;
                }
                io.write(nref, "(A)") << outlin.substr(1, linkar - 1);
                io.write(nref, "(A)") << od.out_comment;
            } else if (rtype == "TABT" || rtype == "TABS") {
                io.write(nref, "('SWAN', I4, T41, 'Swan standard file, version')") << 1;
                io.write(nref, "(A1, '   Data produced by SWAN version ', A)")
                    << od.out_comment << c2.vertxt;
                io.write(nref, "(A1, '   Project: ', A, ';  run number: ', A)")
                    << od.out_comment << c2.projid << c2.projnr;
                if (rtype == "TABT") {
                    io.write(nref, fmt102) << "TABLE";
                } else {
                    if (m.swcomm3.nstatm == 1) {
                        io.write(nref, fmt102) << "TIME" << "time-dependent data";
                        io.write(nref, fmt103) << m.ocpcomm4.itmopt << "time coding option";
                    }
                    if (m.swcomm4.kspher == 0) {
                        io.write(nref, fmt102) << "LOCATIONS" << "locations in x-y-space";
                        crform = "(2F14.4)";
                    } else {
                        io.write(nref, fmt102) << "LONLAT" << "locations in spherical coordinates";
                        crform = "(2F12.6)";
                    }
                    io.write(nref, fmt103) << mip << "number of locations";
                    for (int ip = 1; ip <= mip; ++ip) {
                        io.write(nref, crform.view()) << static_cast<double>(voq(ip, voqr(1)))
                                                      << static_cast<double>(voq(ip, voqr(2)));
                    }
                }
                io.write(nref, fmt102) << "QUANT" << "description of quantities";
                int nkols = nvar;
                for (int jvar = 1; jvar <= nvar; ++jvar) {
                    if (c1.ovsvty(ivtyp(jvar)) > 2) {
                        nkols = nkols + 1;
                    }
                }
                io.write(nref, fmt103) << nkols << "number of quantities in table";
                for (int jvar = 1; jvar <= nvar; ++jvar) {
                    const int ivtype = ivtyp(jvar);
                    if (c1.ovsvty(ivtype) <= 2) {
                        io.write(nref, fmt102) << c1.ovsnam(ivtype) << c1.ovlnam(ivtype);
                        io.write(nref, fmt102) << c1.ovunit(ivtype) << "unit";
                        io.write(nref, fmt104) << c1.ovexcv(ivtype) << "exception value";
                    } else {
                        io.write(nref, fmt102)
                            << "X-" + c1.ovsnam(ivtype).str() << c1.ovlnam(ivtype);
                        io.write(nref, fmt102) << c1.ovunit(ivtype) << "unit";
                        io.write(nref, fmt104) << c1.ovexcv(ivtype) << "exception value";
                        io.write(nref, fmt102) << "Y-" + c1.ovsnam(ivtype).str();
                        io.write(nref, fmt102) << c1.ovunit(ivtype) << "unit";
                        io.write(nref, fmt104) << c1.ovexcv(ivtype) << "exception value";
                    }
                }
            }
        }
    }
#ifdef BARRACUDA_NETCDF
    if (rtype == "TABC") {
        // CALL swn_outnc_appendblock for each quantity, and
        // swn_outnc_close_on_end
        fortran::unported("swn_outnc_appendblock");
    }
#endif
    if (rtype == "TABS") {
        if (m.swcomm3.nstatm == 1) {
            io.write(nref, fmt102) << c1.chtime << "date and time";
        }
    }
    for (int ip = 1; ip <= mip; ++ip) {
        if (!m.m_parall.parll || ionod(ip) == m.m_parall.inode) {
            int linkar = 1;
            outlin = "    ";
            if (rtype == "TABI") {
                fortran::write_internal(outlin.span(1, 8), "(I8)") << ip;
                linkar = 9;
                outlin(linkar) = ' ';
            }
            for (int jvar = 1; jvar <= nvar; ++jvar) {
                const int ivtype = ivtyp(jvar);
                int lfield = 0;
                if (ivtype == 40) {
                    fstr = "(A18)";
                    lfield = 18;
                    assign(outlin.span(linkar, linkar + lfield - 1), c1.chtime.view());
                } else {
                    if (rtype == "TABD") {
                        fstr = od.flt_table;
                        lfield = od.fld_table;
                    } else {
                        fstr = "(F13.X)";
                        lfield = 13;
                        int numdec = std::max(
                            0, 6 - fortran::nint(math::log10(std::abs(c1.ovhexp(ivtype)))));
                        if (numdec > 9) {
                            numdec = 9;
                        }
                        fortran::write_internal(fstr.span(6, 6), "(I1)") << numdec;
                    }
                    fortran::write_internal(outlin.span(linkar, linkar + lfield - 1), fstr.view())
                        << voq(ip, voqr(ivtype));
                    if (c1.ovsvty(ivtype) == 3) {
                        linkar = linkar + lfield + 1;
                        fortran::write_internal(outlin.span(linkar, linkar + lfield - 1),
                                                fstr.view())
                            << voq(ip, voqr(ivtype) + 1);
                    }
                }
                linkar = linkar + lfield + 1;
                assign(outlin.span(linkar - 1, linkar), "  ");
            }
            io.write(nref, "(A)") << outlin.substr(1, linkar - 1);
        }
    }
}

}  // namespace barracuda::swan
