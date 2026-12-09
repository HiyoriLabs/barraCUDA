// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/retstp.hpp"

#include <array>
#include <string_view>
#include <utility>

#include "command/for.hpp"
#include "command/incstr.hpp"
#include "command/inintg.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/node_suffix.hpp"
#include "command/ocpmix.hpp"
#include "command/wrnkey.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/cvmesh.hpp"
#include "grid/swanfindpoint.hpp"
#include "service/readxy.hpp"

namespace barracuda::swan {
namespace {

constexpr std::string_view kF102 = "(A, T41, A)";
constexpr std::string_view kF103 = "(I6, T41, A)";
constexpr std::string_view kF104 = "(F14.6, T41, A)";
constexpr std::string_view kF132 = "('QUANT', /, I6, T41, 'number of quantities in table')";

// FOPS = OPSTMP for the first point set, COPS%NEXTOPS => OPSTMP after it.
void append(model::OutpData& o, model::Opsdat&& opstmp) {
    if (!o.lops) {
        o.fops.resize(1);
        o.fops[0] = std::move(opstmp);
        o.lops = true;
    } else {
        o.fops.push_back(std::move(opstmp));
    }
}

struct Grid {
    fortran::ArrayView<int, 1> xytst;
    fortran::ArrayView<const float, 2> xcgrid;
    fortran::ArrayView<const float, 2> ycgrid;
};

// The heading that the three files share, up to the test points: FORMAT
// 101, 111 and 113, the time coding and the locations.
void heading(model::Modules& m, fortran::Io& io, int unit, const Grid& g) {
    const auto& o2 = m.ocpcomm2;
    const auto& s2 = m.swcomm2;
    const auto& sg = m.swangriddata;
    auto& c4 = m.swcomm4;
    io.write(unit, "('SWAN', I4, T41, 'Swan standard spectral file, version')") << 1;
    io.write(unit, "('$   Data produced by SWAN version ', A)") << o2.vertxt;
    io.write(unit, "('$   Project: ', A, ';  run number: ', A)") << o2.projid << o2.projnr;
    if (m.swcomm3.nstatm == 1) {
        io.write(unit, kF102) << "TIME" << "time-dependent data";
        io.write(unit, kF103) << m.ocpcomm4.itmopt << "time coding option";
    } else {
        io.write(unit, kF102) << "ITER" << "iteration-dependent data";
        io.write(unit, kF103) << 0;
    }
    if (c4.kspher == 0) {
        io.write(unit, kF102) << "LOCATIONS" << "locations in x-y-space";
    } else {
        io.write(unit, kF102) << "LONLAT" << "locations in longitude, latitude";
    }
    io.write(unit, kF103) << c4.nptst << "number of locations";
    if (s2.optg != 5) {
        for (c4.iptst = 1; c4.iptst <= c4.nptst; ++c4.iptst) {
            c4.lxdmp = g.xytst(2 * c4.iptst - 1);
            c4.lydmp = g.xytst(2 * c4.iptst);
            io.write(unit, "(2(1X,F12.2))") << g.xcgrid(c4.lxdmp, c4.lydmp) + s2.xoffs
                                            << g.ycgrid(c4.lxdmp, c4.lydmp) + s2.yoffs;
        }
    } else {
        for (c4.iptst = 1; c4.iptst <= c4.nptst; ++c4.iptst) {
            const int k = g.xytst(c4.iptst);
            io.write(unit, "(2(1X,F12.2))") << sg.xcugrd(k) + s2.xoffs << sg.ycugrd(k) + s2.yoffs;
        }
    }
}

// The frequencies of the S1D and S2D files.
void frequencies(model::Modules& m, fortran::Io& io, int unit,
                 const fortran::ArrayView<const float, 1>& spcsig) {
    const auto& s3 = m.swcomm3;
    if (s3.icur > 0) {
        io.write(unit, kF102) << "RFREQ" << "relative frequencies in Hz";
    } else {
        io.write(unit, kF102) << "AFREQ" << "absolute frequencies in Hz";
    }
    io.write(unit, kF103) << s3.msc << "number of frequencies";
    for (int is = 1; is <= s3.msc; ++is) {
        io.write(unit, "(F10.4)") << spcsig(is) / s3.pi2;
    }
}

// The source terms, in the unit given, with the exception value of
// quantity 7. Returns how many it wrote: Sswell is only there with the
// whitecapping of Ardhuin et al. (IWCAP 8). The PAR file names the wind
// input and the nonlinear interactions differently.
int source_terms(model::Modules& m, fortran::Io& io, int unit, std::string_view units, bool par) {
    struct Term {
        std::string_view name;
        std::string_view description;
    };
    const std::array<Term, 13> terms{{
        {"Swind", par ? "wind source term (of var. dens.)" : "wind source term"},
        {"Swcap", "whitecapping dissipation"},
        {"Sswell", "swell dissipation"},
        {"Sfric", "bottom friction dissipation"},
        {"Svege", "vegetation dissipation"},
        {"Sturb", "turbulent dissipation"},
        {"Smud", "fluid mud dissipation"},
        {"Sice", "dissipation by sea ice"},
        {"Ssurf", "surf breaking dissipation"},
        {"Snl3", par ? "total absolute 3-wave interaction" : "triad interactions"},
        {"Snl4", par ? "total absolute 4-wave interaction" : "quadruplet interactions"},
        {"Sbragg", "Bragg scattering"},
        {"Sqc", "QC scattering"},
    }};
    int count = 0;
    for (const Term& term : terms) {
        if (term.name == "Sswell" && m.swcomm3.iwcap != 8) {
            continue;
        }
        io.write(unit, kF102) << term.name << term.description;
        io.write(unit, kF102) << units << "unit";
        io.write(unit, kF104) << m.swcomm1.ovexcv(7) << "exception value";
        ++count;
    }
    return count;
}

// ICHECK1, the number of quantities a file announces, against ICHECK2, the
// number it has.
void check_quantities(model::Modules& m, fortran::Io& io, int icheck1, int icheck2) {
    if (icheck1 != icheck2) {
        msgerr(m, io, 3, "Internal error: mismatch in # quantities");
    }
}

// INCSTR ('FNAME', FILENM, 'STA', NAME), the node number of a parallel run,
// and FOR (UNIT, FILENM, 'UF', IERR). False when the run must stop.
bool open_file(model::Modules& m, fortran::Io& io, int& unit, std::string_view name) {
    auto& filenm = m.ocpcomm2.filenm;
    incstr(m, io, "FNAME", filenm.span(), "STA", name);
    if (m.m_parall.parll) {
        node_suffix(m);
    }
    int ierr = 0;
    for_(m, io, unit, filenm, "UF", ierr);
    return !stpnow(m, io);
}

}  // namespace

void retstp(model::Modules& m, fortran::Io& io, int lxytst, int* xytst_, const int* kgrpnt_,
            const int* kgrbnd_, const float* xcgrid_, const float* ycgrid_, const float* spcsig_,
            const float* spcdir_) {
    static int ient = 0;
    strace(m, io, ient, "RETSTP");
    const auto& o4 = m.ocpcomm4;
    const auto& s1 = m.swcomm1;
    const auto& s2 = m.swcomm2;
    const auto& s3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const auto& mp = m.m_parall;
    const auto& sg = m.swangriddata;
    const int mxc = s3.mxc;
    const int myc = s3.myc;
    // With MPTST points read, SWAN takes one point more and stores it past
    // XYTST(LXYTST), where SWREAD's allocation has room for it.
    const Grid g{
        .xytst = fortran::ArrayView<int, 1>(xytst_, {fortran::Bounds(1, fortran::kAssumedSize)}),
        .xcgrid = fortran::ArrayView<const float, 2>(xcgrid_, {mxc, myc}),
        .ycgrid = fortran::ArrayView<const float, 2>(ycgrid_, {mxc, myc}),
    };
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {s3.msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {s3.mdc, 6});

    const int mptst = s2.optg != 5 ? lxytst / 2 : lxytst;
    // Neither WRNKEY nor the message sets LOCGRI, which starts false, as
    // -finit-local-zero starts SWAN's locals: both read grid indices.
    bool locgri = false;
    inkeyw(m, io, "STA", "IJ");
    if (s3.mcgrd > 1 || sg.nverts > 0) {
        if (keywis(m, io, "XY")) {
            locgri = true;
        } else if (keywis(m, io, "IJ")) {
            locgri = false;
        } else {
            wrnkey(m, io);
        }
    } else {
        msgerr(m, io, 3, "command READ BOT or READ UNSTRUC must precede command TEST");
    }

    // XP and YP are undefined in SWAN when the points are grid indices;
    // the message of an inactive point writes them. The port takes 0.
    float xp = 0.F;
    float yp = 0.F;
l10:
    if (locgri) {
        readxy(m, io, "X", "Y", xp, yp, "REP", -1.E10F, -1.E10F);
        if (xp < -.9E10F) {
            c4.lxdmp = 0;
            goto l60;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        // A point that is not in the grid but in the box around it is left
        // out without a message.
        const auto in_box = [&] {
            return xp >= s3.xcgmin && xp <= s3.xcgmax && yp >= s3.ycgmin && yp <= s3.ycgmax;
        };
        if (s2.optg != 5) {
            float xc = 0.F;
            float yc = 0.F;
            cvmesh(m, io, xp, yp, xc, yc, kgrpnt_, xcgrid_, ycgrid_, kgrbnd_);
            if (xc < 0.F) {
                if (in_box()) {
                    goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
                }
                goto l40;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
            c4.lxdmp = fortran::nint(xc) + mp.mxf - 1;
            c4.lydmp = fortran::nint(yc) + mp.myf - 1;
            if (o4.itest >= 30) {
                io.write(o4.prtest, "(' test point ', 2F12.2, ' to grid point ', 2I4)")
                    << xp + s2.xoffs << yp + s2.yoffs << c4.lxdmp << c4.lydmp;
            }
        } else {
            int k = 0;
            swanfindpoint(m, io, xp, yp, k);
            if (k < 0) {
                if (in_box()) {
                    goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
                }
                goto l40;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
            c4.lxdmp = k;
            if (o4.itest >= 30) {
                io.write(o4.prtest, "(' test point ', 2F12.2, ' to vertex ', I6)")
                    << xp + s2.xoffs << yp + s2.yoffs << c4.lxdmp;
            }
        }
    } else {
        inintg(m, io, "I", c4.lxdmp, "REP", -1);
        if (c4.lxdmp < 0) {
            goto l60;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        if (s2.optg != 5) {
            inintg(m, io, "J", c4.lydmp, "REQ", 0);
        }
    }

    if (s2.optg != 5) {
        if (c4.lxdmp >= 0 && c4.lxdmp <= mp.mxcgl - 1 && c4.lydmp >= 0 &&
            c4.lydmp <= mp.mycgl - 1) {
            c4.lxdmp = c4.lxdmp - mp.mxf + 1;
            c4.lydmp = c4.lydmp - mp.myf + 1;
            if (c4.lxdmp >= 0 && c4.lxdmp <= mxc - 1 && c4.lydmp >= 0 && c4.lydmp <= myc - 1) {
                if (kgrpnt(c4.lxdmp + 1, c4.lydmp + 1) > 1) {
                    c4.nptst += 1;
                    g.xytst(2 * c4.nptst - 1) = c4.lxdmp + 1;
                    g.xytst(2 * c4.nptst) = c4.lydmp + 1;
                    goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
                }
            } else {
                goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
        }
    } else {
        if (c4.lxdmp >= 1 && c4.lxdmp <= sg.nverts) {
            c4.nptst += 1;
            g.xytst(c4.nptst) = c4.lxdmp;
            goto l50;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
    }

l40:
    msgerr(m, io, 1, "test point is not active");
    io.write(o4.printf, "*") << xp + s2.xoffs << yp + s2.yoffs;
l50:
    if (c4.nptst <= mptst) {
        goto l10;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    msgerr(m, io, 2, "Too many test points");

    // Generate the output point set 'TESTPNTS'.
l60: {
    model::Opsdat opstmp;
    opstmp.psname = "TESTPNTS";
    opstmp.pstype = "P";
    opstmp.mip = c4.nptst;
    opstmp.xp.allocate({c4.nptst});
    opstmp.yp.allocate({c4.nptst});
    if (s2.optg != 5) {
        for (c4.iptst = 1; c4.iptst <= c4.nptst; ++c4.iptst) {
            c4.lxdmp = g.xytst(2 * c4.iptst - 1);
            c4.lydmp = g.xytst(2 * c4.iptst);
            opstmp.xp(c4.iptst) = g.xcgrid(c4.lxdmp, c4.lydmp);
            opstmp.yp(c4.iptst) = g.ycgrid(c4.lxdmp, c4.lydmp);
        }
    } else {
        for (c4.iptst = 1; c4.iptst <= c4.nptst; ++c4.iptst) {
            const int k = g.xytst(c4.iptst);
            opstmp.xp(c4.iptst) = sg.xcugrd(k);
            opstmp.yp(c4.iptst) = sg.ycugrd(k);
        }
    }
    append(m.outp_data, std::move(opstmp));
}

    // The integral parameters of the source terms in the test points.
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "PAR")) {
        if (!open_file(m, io, c4.ifpar, "SWSRCPA")) {
            return;
        }
        heading(m, io, c4.ifpar, g);
        const int icheck1 = s3.iwcap != 8 ? 14 : 15;
        io.write(c4.ifpar, kF132) << icheck1;
        io.write(c4.ifpar, kF102) << s1.ovsnam(10) << s1.ovlnam(10);
        io.write(c4.ifpar, kF102) << s1.ovunit(10) << "unit";
        io.write(c4.ifpar, kF104) << s1.ovexcv(10) << "exception value";
        io.write(c4.ifpar, kF102) << s1.ovsnam(28) << s1.ovlnam(28);
        io.write(c4.ifpar, kF102) << s1.ovunit(28) << "unit";
        io.write(c4.ifpar, kF104) << s1.ovexcv(28) << "exception value";
        check_quantities(m, io, icheck1, 2 + source_terms(m, io, c4.ifpar, "m2/s", true));
    }

    // The source terms as 1D spectra in the test points.
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "S1D")) {
        if (!open_file(m, io, c4.ifs1d, "SWSRC1D")) {
            return;
        }
        heading(m, io, c4.ifs1d, g);
        frequencies(m, io, c4.ifs1d, spcsig);
        const int icheck1 = s3.iwcap != 8 ? 13 : 14;
        io.write(c4.ifs1d, kF132) << icheck1;
        io.write(c4.ifs1d, kF102) << "VaDens" << "variance densities";
        io.write(c4.ifs1d, kF102) << "m2/Hz" << "unit";
        io.write(c4.ifs1d, kF104) << 0.F << "exception value";
        check_quantities(m, io, icheck1, 1 + source_terms(m, io, c4.ifs1d, "m2", false));
    }

    // The source terms as 2D spectra in the test points.
    inkeyw(m, io, "STA", " ");
    if (keywis(m, io, "S2D")) {
        if (!open_file(m, io, c4.ifs2d, "SWSRC2D")) {
            return;
        }
        heading(m, io, c4.ifs2d, g);
        frequencies(m, io, c4.ifs2d, spcsig);
        io.write(c4.ifs2d, kF102) << "CDIR" << "spectral Cartesian directions in degr";
        io.write(c4.ifs2d, kF103) << s3.mdc << "number of directions";
        for (int id = 1; id <= s3.mdc; ++id) {
            io.write(c4.ifs2d, "(F10.4)") << spcdir(id, 1) * 180.F / s3.pi;
        }
        const int icheck1 = s3.iwcap != 8 ? 13 : 14;
        io.write(c4.ifs2d, kF132) << icheck1;
        io.write(c4.ifs2d, kF102) << "VaDens" << "variance densities";
        io.write(c4.ifs2d, kF102) << "m2/Hz/degr" << "unit";
        io.write(c4.ifs2d, kF104) << 0.F << "exception value";
        check_quantities(m, io, icheck1, 1 + source_terms(m, io, c4.ifs2d, "m2/degr", false));
    }
}

}  // namespace barracuda::swan
