// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/swreoq.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/for.hpp"
#include "command/ignore.hpp"
#include "command/incstr.hpp"
#include "command/inctim.hpp"
#include "command/inintg.hpp"
#include "command/initvd.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/mkpath.hpp"
#include "command/node_suffix.hpp"
#include "command/ocpmix.hpp"
#include "command/svartp.hpp"
#include "command/swnmps.hpp"
#include "fortran/character.hpp"
#include "fortran/unported.hpp"

namespace barracuda::swan {
namespace {

// IEXPT: the quantities PARTITIONS adds after the partition parameters.
constexpr std::array<int, 10> kIexpt{1, 2, 4, 5, 10, 12, 13, 16, 17, 26};

#ifdef BARRACUDA_NETCDF
// Whether SWAN built with -netcdf writes the file in NetCDF: its name has .NC
// or .nc in it.
bool netcdf_file(std::string_view filenm) {
    return fortran::index(filenm, ".NC") != 0 || fortran::index(filenm, ".nc") != 0;
}

// SPECOUT's options for a NetCDF file, in the order SWAN reads them, and the
// flag each adds to OQI(4): monthly files, scaled energies, compression, the
// spectra as a map, and no auxiliary variables.
constexpr std::array<std::pair<const char*, int>, 5> kSpecoutOptions{
    {{"MON", 1}, {"ESCA", 2}, {"COMP", 4}, {"MDGRID", 8}, {"NOAUX", 16}}};
#endif

// TYPE AUXT: a quantity of the request while it is read, and its factor.
struct Auxt {
    int i{};
    float r{};
};

// FORQ = ORQTMP for the first request, CORQ%NEXTORQ => ORQTMP after it.
void append(model::OutpData& o, model::Orqdat&& orqtmp) {
    if (!o.lorq) {
        o.forq.resize(1);
        o.forq[0] = std::move(orqtmp);
        o.lorq = true;
    } else {
        o.forq.push_back(std::move(orqtmp));
    }
}

void count_request(model::Modules& m, fortran::Io& io) {
    auto& o = m.outp_data;
    o.nreoq += 1;
    if (o.nreoq > model::OutpData::max_outp_req) {
        msgerr(m, io, 2, "too many output requests");
    }
}

// OUTP_FILES(NREOQ) = FILENM. After MAX_OUTP_REQ requests SWAN writes past
// the array; the port keeps no name.
void keep_file_name(model::Modules& m) {
    auto& o = m.outp_data;
    if (o.nreoq <= model::OutpData::max_outp_req) {
        o.outp_files(o.nreoq) = m.ocpcomm2.filenm;
    }
}

// OVSVTY(IVTYPE). An unknown keyword makes IVTYPE 0, and SWAN reads
// OVSVTY(0), before the array: padding, 0, in the reference build.
int ovsvty(const model::Modules& m, int ivtype) {
    return ivtype >= 1 ? m.swcomm1.ovsvty(ivtype) : 0;
}

// The checks of a quantity: no output of it allowed, or a partition
// parameter asked by its number. False after the message.
bool allowed(model::Modules& m, fortran::Io& io, int ivtype) {
    static constexpr std::array<std::string_view, 7> kParameters{
        "PTHSIGN", "PTRTP", "PTWLEN", "PTDIR", "PTDSPR", "PTWFRAC", "PTSTEEPNESS"};
    if (ovsvty(m, ivtype) == 5) {
        msgerr(m, io, 2, "Type of output not allowed for this quantity");
    } else if (ivtype > 100 && ivtype < 170 && ivtype % 10 != 0) {
        const auto parameter = kParameters.at(static_cast<std::size_t>((ivtype - 100) / 10));
        msgerr(m, io, 2,
               "Invalid partitioning output specification. Use " + std::string(parameter) +
                   " instead.");
    } else {
        return true;
    }
    io.write(m.ocpcomm4.printf, "*") << " -> " << m.swcomm1.ovsnam(ivtype);
    return false;
}

// The quantities COMPDA keeps for output: the first request of one gives it
// the next index, MCMVAR. BLOCK also keeps the setup (36, JZEL).
void compda_variable(model::Swcomm3& c3, int ivtype, bool setup) {
    int* j = nullptr;
    switch (ivtype) {
        case 36:
            j = setup ? &c3.jzel : nullptr;
            break;
        case 50:
            j = &c3.jpbot;
            break;
        case 54:
            j = &c3.jdsxb;
            break;
        case 55:
            j = &c3.jdsxs;
            break;
        case 56:
            j = &c3.jdsxw;
            break;
        case 57:
            j = &c3.jdsxv;
            break;
        case 60:
            j = &c3.jgenr;
            break;
        case 61:
            j = &c3.jgsxw;
            break;
        case 62:
            j = &c3.jreds;
            break;
        case 63:
            j = &c3.jrsxq;
            break;
        case 64:
            j = &c3.jrsxt;
            break;
        case 65:
            j = &c3.jtran;
            break;
        case 66:
            j = &c3.jtsxg;
            break;
        case 67:
            j = &c3.jtsxt;
            break;
        case 68:
            j = &c3.jtsxs;
            break;
        case 69:
            j = &c3.jrads;
            break;
        case 72:
            j = &c3.jdsxt;
            break;
        case 74:
            j = &c3.jdsxm;
            break;
        case 75:
            j = &c3.jdsxl;
            break;
        case 76:
            j = &c3.jdsxi;
            break;
        case 79:
            j = &c3.jrsxb;
            break;
        case 80:
            j = &c3.jrsxc;
            break;
        default:
            break;
    }
    if (j != nullptr && *j <= 1) {
        c3.mcmvar += 1;
        *j = c3.mcmvar;
        c3.alocmp = true;
    }
}

// LADDS: the quantity is extra output.
void extra_output(model::Swcomm3& c3, int ivtype) {
    if (ivtype == 7 || ivtype == 9 || (ivtype >= 54 && ivtype <= 57) || ivtype >= 60) {
        c3.ladds = true;
    }
}

// A partition parameter: its value for the wind sea and NOSWLL swells.
void partitions(const model::Modules& m, std::vector<Auxt>& quantities, int ivtype, float dfac) {
    const int noswll = static_cast<int>(m.swcomm1.outpar(51));
    for (int ivt = ivtype; ivt <= ivtype + noswll; ++ivt) {
        quantities.push_back({ivt, dfac});
    }
}

void unit_ignored(model::Modules& m, fortran::Io& io) {
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "UNIT")) {
        msgerr(m, io, 1, "UNIT is ignored in this version");
    }
}

// OUTPUT [tbeg] [delt]: the times of the request.
void output_times(model::Modules& m, fortran::Io& io, model::Orqdat& orqtmp) {
    auto& c3 = m.swcomm3;
    if (c3.nstatm == 0) {
        msgerr(m, io, 3, "time information not allowed in stationary mode");
    }
    c3.nstatm = 1;
    inctim(m, io, m.ocpcomm4.itmopt, "TBEG", orqtmp.oqr(1), "REQ", 0.0);
    initvd(m, io, "DELT", orqtmp.oqr(2), "REQ", 0.0);
}

// The PVD file that collects the time steps of VTK block output, with the
// directory for them. False when the file could not be opened.
bool pvd(model::Modules& m, fortran::Io& io) {
    auto& o = m.outp_data;
    const auto& c2 = m.ocpcomm2;
    auto& filenm = m.ocpcomm2.filenm;
    bool lc = false;
    int ilpos = fortran::index(filenm.view(), ".VT");
    if (ilpos == 0) {
        lc = true;
        ilpos = fortran::index(filenm.view(), ".vt");
    }
    if (lc) {
        write_substring(filenm, ilpos + 1, ilpos + 3, "(A3)", "pvd");
    } else {
        // A record of one character: gfortran stops with End of record, and
        // writes every unit's buffer to its file as it stops.
        io.flush_all();
        write_substring(filenm, ilpos + 3, ilpos + 3, "(A3)", "PVD");
    }
    int nref = 0;
    int iostat = -1;
    for_(m, io, nref, filenm, "UF", iostat);
    if (stpnow(m, io)) {
        return false;
    }
    if (o.nreoq <= model::OutpData::max_outp_req) {
        o.upvdf(o.nreoq) = nref;
    }
    io.write(nref, "(A)") << o.xmllin1.trimmed();
    io.write(nref, "(A)") << o.xmllin2.trimmed();
    o.vtkline = std::string("  This file was generated by SWAN version ") +
                std::string(c2.vertxt.trimmed()) +
                "; project: " + std::string(c2.projid.trimmed()) +
                "; run number: " + std::string(c2.projnr.trimmed());
    io.write(nref, "(A)") << o.vtkline.trimmed();
    io.write(nref, "(A)") << o.xmllin3.trimmed();
    io.write(nref, "(A)") << o.pvdlin1.trimmed();
    io.write(nref, "(A)") << o.pvdlin2.trimmed();

    Filename outdir;
    outdir = std::string(filenm.substr(1, ilpos - 1)) + (lc ? "_output" : "_OUTPUT");
    int ierr = 0;
    mkpath(m, io, outdir.view(), ierr);
    if (ierr != 0) {
        outdir = ".";
    }
    if (o.nreoq <= model::OutpData::max_outp_req) {
        o.vtkdir(o.nreoq) = outdir;
    }
    if (m.m_parall.parll) {
        for (int iproc = 1; iproc <= m.m_parall.nproc; ++iproc) {
            fortran::Character<4> pnum;
            fortran::write_internal(pnum.span(), "(A1,I3.3)") << (lc ? "p" : "P") << iproc;
            mkpath(m, io,
                   std::string(outdir.trimmed()) + std::string(c2.dirch2.view()) +
                       std::string(pnum.view()),
                   ierr);
        }
        if (ierr != 0) {
            fortran::Character<80> msgstr;
            fortran::write_internal(msgstr.span(), "(A,I5)")
                << "Error while creating folders - status error =" << ierr;
            msgerr(m, io, 3, msgstr.trimmed());
        }
    }
    return true;
}

}  // namespace

void swreoq(model::Modules& m, fortran::Io& io, bool& found) {
    static int ient = 0;
    strace(m, io, ient, "SWREOQ");
    auto& c1 = m.swcomm1;
    auto& c3 = m.swcomm3;
    const auto& c4 = m.ocpcomm4;
    auto& o = m.outp_data;
    auto& filenm = m.ocpcomm2.filenm;
    const bool parll = m.m_parall.parll;

    fortran::Character<16> psname;
    fortran::Character<1> stype;
    int mip = 0;
    int ierr = 0;

    // BLOCK 'sname' HEADER/NOHEADER 'fname' (LAYOUT [idla]) <quantities>
    // ([unit]) (OUTPUT [tbeg] [delt])
    if (keywis(m, io, "BLO")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (BLO) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        swnmps(m, io, psname.span(), stype, mip, ierr);
        if (ierr != 0) {
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        if (stype != "F" && stype != "H" && stype != "U") {
            msgerr(m, io, 2, "Set of output locations is not correct type");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Orqdat orqtmp;
        count_request(m, io);
        int idlao = 1;
        float dfac = 0.F;
        fortran::Character<4> rtype;
        inkeyw(m, io, "REQ", " ");
        if (keywis(m, io, "NOHEAD") || keywis(m, io, "FIL")) {
            incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
            dfac = 1.F;
            inkeyw(m, io, "STA", " ");
            if (keywis(m, io, "LONG")) {
                msgerr(m, io, 2, "option LONG disabled; use OUTP OPT");
            }
            rtype = "BLKD";
        } else {
            ignore(m, io, "HEAD");
            ignore(m, io, "PAP");
            dfac = -1.F;
            incstr(m, io, "FNAME", filenm.span(), "STA", " ");
            rtype = "BLKP";
            if (fortran::index(filenm.view(), ".MAT") != 0 ||
                fortran::index(filenm.view(), ".mat") != 0) {
                msgerr(m, io, 4, "No header allowed for Matlab files");
                return;
            }
        }
        const bool vtk =
            fortran::index(filenm.view(), ".VT") != 0 || fortran::index(filenm.view(), ".vt") != 0;
        if (vtk) {
            dfac = 1.F;
            rtype = "BLKV";
        }
        int nref = 0;
        if (filenm == " ") {
            nref = c4.printf;
        } else if (parll && !vtk) {
            node_suffix(m);
        }
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "LAY")) {
            inintg(m, io, "IDLA", idlao, "REQ", 0);
            inkeyw(m, io, "REQ", " ");
#ifdef BARRACUDA_NETCDF
            // SWAN built with -netcdf allows layout 5 too.
            const bool layout5 = idlao == 5;
#else
            constexpr bool layout5 = false;
#endif
            if (idlao != 1 && idlao != 3 && idlao != 4 && !layout5) {
                msgerr(m, io, 2, "Illegal value for IDLA");
            }
        }
        orqtmp.oqr(1) = -1.0;
        orqtmp.oqr(2) = -1.0;
        orqtmp.rqtype = rtype;
        orqtmp.psname = psname;
        orqtmp.oqi(1) = nref;
        orqtmp.oqi(2) = o.nreoq;
        orqtmp.oqi(3) = 0;
        orqtmp.oqi(4) = idlao;
        keep_file_name(m);

        std::vector<Auxt> quantities;
        int ivtype = 0;
        for (;;) {
            svartp(m, io, ivtype);
            if (ivtype == 98 || ivtype == 999) {
                break;
            }
#ifdef BARRACUDA_NETCDF
            if (netcdf_file(filenm.view()) && ivtype > 2) {
                // CALL stnames_init; IF (STNAMES(IVTYPE,1).EQ.' ') CALL MSGERR (2,
                // 'netCDF output not allowed for '//TRIM(FILENM))
                fortran::unported("stnames_init");
            }
#endif
            inreal(m, io, "UNIT", dfac, "STA", -1.F);
            if (!allowed(m, io, ivtype)) {
                continue;
            }
            if (ivtype > 0 && ivtype < 100) {
                quantities.push_back({ivtype, dfac});
                if (ivtype == 6) {
                    c1.iubotr = 1;
                }
                compda_variable(c3, ivtype, true);
                extra_output(c3, ivtype);
            } else if (ivtype < 170) {
                partitions(m, quantities, ivtype, dfac);
            } else if (ivtype == 170) {
                // PARTITIONS: all partition parameters, and the quantities
                // they go with.
                quantities.push_back({171, dfac});
                for (int ivt = 100; ivt <= 159; ++ivt) {
                    quantities.push_back({ivt, dfac});
                }
                for (const int ivt : kIexpt) {
                    quantities.push_back({ivt, dfac});
                }
            }
        }
        const int nvar = static_cast<int>(quantities.size());
        if (nvar > 0) {
            orqtmp.ivtyp.allocate({nvar});
            orqtmp.fac.allocate({nvar});
            for (int jj = 1; jj <= nvar; ++jj) {
                orqtmp.ivtyp(jj) = quantities[static_cast<std::size_t>(jj - 1)].i;
                orqtmp.fac(jj) = quantities[static_cast<std::size_t>(jj - 1)].r;
            }
        }
        if (ivtype == 98) {
            output_times(m, io, orqtmp);
            if (vtk && m.m_parall.iammaster && !pvd(m, io)) {
                return;
            }
        }
        orqtmp.oqi(3) = nvar;
        if (nvar == 0) {
            orqtmp.ivtyp.allocate({0});
            orqtmp.fac.allocate({0});
        }
        append(o, std::move(orqtmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // TABLE 'sname' HEADER/NOHEADER/INDEXED 'fname' <quantities>
    // (OUTPUT [tbeg] [delt])
    if (keywis(m, io, "TAB")) {
        swnmps(m, io, psname.span(), stype, mip, ierr);
        if (ierr != 0) {
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Orqdat orqtmp;
        count_request(m, io);
        fortran::Character<4> rtype;
        inkeyw(m, io, "STA", "HEAD");
        if (keywis(m, io, "NOHEAD") || keywis(m, io, "FIL")) {
            rtype = "TABD";
        } else if (keywis(m, io, "IND")) {
            rtype = "TABI";
        } else if (keywis(m, io, "SWAN")) {
            rtype = "TABS";
        } else if (keywis(m, io, "STAB")) {
            rtype = "TABT";
        } else {
            ignore(m, io, "HEAD");
            ignore(m, io, "PAP");
            rtype = "TABP";
        }
        orqtmp.oqr(1) = -1.0;
        orqtmp.oqr(2) = -1.0;
        orqtmp.rqtype = rtype;
        incstr(m, io, "FNAME", filenm.span(), "STA", " ");
        int nref = 0;
        if (filenm != "    ") {
#ifdef BARRACUDA_NETCDF
            if (netcdf_file(filenm.view())) {
                rtype = "TABC";
                orqtmp.rqtype = rtype;
            }
#endif
            if (parll) {
                node_suffix(m);
            }
        } else {
            nref = c4.printf;
        }
        orqtmp.psname = psname;
        orqtmp.oqi(1) = nref;
        orqtmp.oqi(2) = o.nreoq;
        keep_file_name(m);
        orqtmp.oqi(3) = 0;

        // TABLE has no factors: SWAN gives the partitions its undefined DFAC
        // and drops them.
        constexpr float dfac = 0.F;
        std::vector<Auxt> quantities;
        int ivtype = 0;
        for (;;) {
            svartp(m, io, ivtype);
            if (ivtype == 98 || ivtype == 999) {
                break;
            }
#ifdef BARRACUDA_NETCDF
            if (netcdf_file(filenm.view()) && ivtype > 2 && ivtype != 40) {
                // CALL stnames_init; IF (STNAMES(IVTYPE,1).EQ.' ') CALL MSGERR (2,
                // 'netCDF table does not support '//OVKEYW(IVTYPE))
                fortran::unported("stnames_init");
            }
#endif
            if (!allowed(m, io, ivtype)) {
                continue;
            }
            if (ivtype > 0 && ivtype < 100) {
                quantities.push_back({ivtype, dfac});
                if (ivtype == 18) {
                    c1.iubotr = 1;
                }
                compda_variable(c3, ivtype, false);
                extra_output(c3, ivtype);
                unit_ignored(m, io);
            } else if (ivtype < 170) {
                partitions(m, quantities, ivtype, dfac);
                unit_ignored(m, io);
            }
        }
        const int nvar = static_cast<int>(quantities.size());
        if (nvar > 0) {
            orqtmp.ivtyp.allocate({nvar});
            for (int jj = 1; jj <= nvar; ++jj) {
                orqtmp.ivtyp(jj) = quantities[static_cast<std::size_t>(jj - 1)].i;
            }
        }
#ifdef BARRACUDA_NETCDF
        // A NetCDF table scales each quantity by 1.
        if (rtype == "TABC") {
            orqtmp.fac.allocate({nvar}, 1.F);
        } else
#endif
        {
            orqtmp.fac.allocate({0});
        }
        if (ivtype == 98) {
            output_times(m, io, orqtmp);
        }
        orqtmp.oqi(3) = nvar;
        if (nvar == 0) {
            orqtmp.ivtyp.allocate({0});
            orqtmp.fac.allocate({0});
        }
        append(o, std::move(orqtmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    if (keywis(m, io, "PLO")) {
        msgerr(m, io, 2, "Keyword PLO... is no longer maintained");
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // SPECOUT 'sname' SPEC1D/SPEC2D ABS/REL S/L 'fname' (OUTPUT [tbeg] [delt])
    if (keywis(m, io, "SPEC")) {
        swnmps(m, io, psname.span(), stype, mip, ierr);
        if (ierr != 0) {
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Orqdat orqtmp;
        count_request(m, io);
        fortran::Character<4> rtype;
        inkeyw(m, io, "STA", "SPEC2D");
        if (keywis(m, io, "FS1D") || keywis(m, io, "SPEC1D")) {
            rtype = "SPE1";
        } else {
            ignore(m, io, "SFD");
            ignore(m, io, "SPEC2D");
            rtype = "SPEC";
        }
        inkeyw(m, io, "STA", "ABS");
        if (keywis(m, io, "REL")) {
            rtype(3) = 'R';
        } else {
            ignore(m, io, "ABS");
        }
        inkeyw(m, io, "STA", "S");
        if (keywis(m, io, "L")) {
            if (rtype(3) == 'R') {
                rtype(3) = 'L';
            } else if (rtype(3) == 'E') {
                rtype(3) = 'B';
            }
        } else {
            ignore(m, io, "S");
        }
        orqtmp.oqr(1) = -1.0;
        orqtmp.oqr(2) = -1.0;
        orqtmp.rqtype = rtype;
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        if (parll) {
            node_suffix(m);
        }
        orqtmp.psname = psname;
        orqtmp.oqi(1) = 0;
        orqtmp.oqi(2) = o.nreoq;
        keep_file_name(m);
#ifdef BARRACUDA_NETCDF
        // The options of a NetCDF file, as flags in OQI(4), which SWAN reads
        // whatever the file's name.
        orqtmp.oqi(4) = 0;
        for (const auto& [keyword, flag] : kSpecoutOptions) {
            inkeyw(m, io, "STA", " ");
            if (keywis(m, io, keyword)) {
                orqtmp.oqi(4) = orqtmp.oqi(4) + flag;
            }
        }
        inkeyw(m, io, "STA", " ");
#endif
        orqtmp.oqi(3) = 0;
        orqtmp.ivtyp.allocate({0});
        orqtmp.fac.allocate({0});
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "OUT")) {
            output_times(m, io, orqtmp);
            if (c3.nstatm == 0) {
                msgerr(m, io, 2, "time input not allowed in stationary mode");
            }
        }
        append(o, std::move(orqtmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // NESTOUT 'sname' 'fname' (OUTPUT [tbeg] [delt])
    if (keywis(m, io, "NEST")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (NEST) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        swnmps(m, io, psname.span(), stype, mip, ierr);
        if (ierr != 0) {
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        if (stype != "N") {
            msgerr(m, io, 2, "Set of output locations is not correct type");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Orqdat orqtmp;
        count_request(m, io);
        orqtmp.oqr(1) = -1.0;
        orqtmp.oqr(2) = -1.0;
        orqtmp.rqtype = "SPRC";
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        if (parll) {
            node_suffix(m);
        }
        orqtmp.psname = psname;
        orqtmp.oqi(1) = 0;
        orqtmp.oqi(2) = o.nreoq;
        keep_file_name(m);
        orqtmp.oqi(3) = 0;
#ifdef BARRACUDA_NETCDF
        // A NetCDF file's spectra are scaled, without auxiliary variables.
        if (netcdf_file(filenm.view())) {
            orqtmp.oqi(4) = 18;
        }
#endif
        orqtmp.ivtyp.allocate({0});
        orqtmp.fac.allocate({0});
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "OUT")) {
            output_times(m, io, orqtmp);
            if (c3.nstatm == 0) {
                msgerr(m, io, 2, "time input not allowed in stationary mode");
            }
        }
        append(o, std::move(orqtmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    return;

l800:
    found = true;
}

}  // namespace barracuda::swan
