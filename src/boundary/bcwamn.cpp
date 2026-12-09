// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "boundary/bcwamn.hpp"

#include <cmath>
#include <span>

#include "command/copych.hpp"
#include "command/for.hpp"
#include "command/ignore.hpp"
#include "command/indble.hpp"
#include "command/inintg.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void bcwamn(model::Modules& m, fortran::Io& io, std::string_view /*fbcnam*/,
            std::string_view /*bctype*/, model::Bspcdat& bspfil, const float* xcgrid_,
            const float* ycgrid_, const int* kgrpnt_, const int* xytst_) {
    static int ient = 0;
    strace(m, io, ient, "BCWAMN");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    const model::Swcomm3& c3 = m.swcomm3;
    model::Swcomm4& s4 = m.swcomm4;
    model::MBndspec& bs = m.m_bndspec;
    auto& filenm = m.ocpcomm2.filenm;
    auto& bfiled = bspfil.bfiled;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {fortran::kAssumedSize});

    const int istatf = 1;
    const int ioptt = 6;
    // The list file, whose first line names the first data file.
    int ndsl = 0;
    int iostat = 0;
    for_(m, io, ndsl, filenm, "OF", iostat);
    if (stpnow(m, io)) {
        return;
    }
    io.read(ndsl, "(A36)") >> filenm;

    // After another keyword SWAN leaves BTYPE undefined, NUL as
    // -finit-local-zero starts it, and reads the file as WAMW.
    fortran::Character<4> btype;
    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "FRE")) {
        btype = "WAMF";
    } else if (keywis(m, io, "UNF")) {
        inkeyw(m, io, "REQ", " ");
        if (keywis(m, io, "WK")) {
            btype = "WAMW";
        } else {
            ignore(m, io, "CRAY");
            btype = "WAMC";
        }
    }
    const bool free = btype == "WAMF";

    int ndsd = 0;
    iostat = 0;
    for_(m, io, ndsd, filenm, free ? "OF" : "OU", iostat);
    if (stpnow(m, io)) {
        return;
    }
    for (int i = 1; i <= 20; ++i) {
        bfiled(i) = 0;
    }
    double xlon0 = 0.;
    double xlat0 = 0.;
    indble(m, io, "XGC", xlon0, "STA", -999.);
    indble(m, io, "YGC", xlat0, "STA", -999.);
    inintg(m, io, "LWDATE", c2.lwdate, "STA", 12);

    float xang = 0.F;
    float xfre = 0.F;
    float thd = 0.F;
    float fr1 = 0.F;
    float co = 0.F;
    float xbou = 0.F;
    float xdelc = 0.F;
    {
        fortran::Transfer read = free ? io.read(ndsd, "*") : io.read_unformatted(ndsd);
        read >> xang >> xfre >> thd >> fr1 >> co >> xbou >> xdelc;
    }
    const int nbounc = fortran::nint(xbou);
    const int nang = fortran::nint(xang);
    const int dorder = -1;
    const int nfre = fortran::nint(xfre);
    const int nhedf = 1;
    const int nhedt = 0;
    const int nheds = 1;
    if (c4.itest >= 80) {
        io.write(c4.printf, "*") << " Number of frequencies in WAM:" << nfre;
        io.write(c4.printf, "*") << " Number of directions in WAM:" << nang;
        io.write(c4.printf, "*") << " Lowest frequency in WAM:" << fr1;
        io.write(c4.printf, "*") << " fi/fi-1 in WAM:" << co;
    }

    bspfil.bspdir.allocate({nang});
    for (int idw = nang; idw >= 1; --idw) {
        bspfil.bspdir((nang - idw) + 1) =
            ((c3.dnorth * c3.degrad) - thd) -
            ((static_cast<float>(idw - 1) * c3.pi2) / static_cast<float>(nang));
    }
    if (c4.itest >= 50) {
        fortran::Transfer write = io.write(c4.prtest, "(' WAMNEST dirs ', I3, (/, 20F6.0))");
        write << nang;
        for (int idw = 1; idw <= nang; ++idw) {
            write << (bspfil.bspdir(idw) * 180.F) / c3.pi;
        }
    }
    bspfil.bspfrq.allocate({nfre});
    bspfil.bspfrq(1) = c3.pi2 * fr1;
    for (int isw = 2; isw <= nfre; ++isw) {
        bspfil.bspfrq(isw) = co * bspfil.bspfrq(isw - 1);
    }
    if (c4.itest >= 50) {
        fortran::Transfer write = io.write(c4.prtest, "(' WAMNEST freqs ', I3, (/, 20F6.2))");
        write << nfre;
        for (int isw = 1; isw <= nfre; ++isw) {
            write << (bspfil.bspfrq(isw) * 180.F) / c3.pi;
        }
    }
    if (nbounc == 1) {
        msgerr(m, io, 3, "WAM nest does not work with only one nesting point");
    }

    // The locations, and the smallest steps between consecutive ones. The
    // spectra, which only RBFILE reads, are skipped.
    fortran::Array<double, 1> xpwam({nbounc});
    fortran::Array<double, 1> ypwam({nbounc});
    float spaux = 0.F;
    int iipt2 = 0;
    double dxwam = 180.;
    double dywam = 180.;
    fortran::Character<14> cdate;
    for (int ibounc = 1; ibounc <= nbounc; ++ibounc) {
        float xlon = 0.F;
        float xlat = 0.F;
        float emean = 0.F;
        float thq = 0.F;
        float fmean = 0.F;
        if (free) {
            double ddate = 0.;
            io.read(ndsd, "*") >> xlon >> xlat >> ddate >> emean >> thq >> fmean;
            if (ibounc == 1 && c4.itest >= 80) {
                io.write(c4.prtest, "*") << " WAMNEST starting time " << ddate;
            }
            for (int ifre = 1; ifre <= nfre; ++ifre) {
                fortran::Transfer read = io.read(ndsd, "*");
                for (int ii = 1; ii <= nang; ++ii) {
                    read >> spaux;
                }
            }
        } else {
            if (btype == "WAMC") {
                float xdate = 0.F;
                io.read_unformatted(ndsd) >> xlon >> xlat >> xdate >> emean >> thq >> fmean;
                if (ibounc == 1 && c4.itest >= 80) {
                    io.write(c4.prtest, "*") << " WAMNEST starting time " << xdate;
                }
            } else {
                io.read_unformatted(ndsd) >> xlon >> xlat >> cdate.span(1, c2.lwdate) >> emean >>
                    thq >> fmean;
                if (ibounc == 1 && c4.itest >= 80) {
                    io.write(c4.prtest, "*")
                        << " WAMNEST starting time " << cdate.substr(1, c2.lwdate);
                }
            }
            fortran::Transfer read = io.read_unformatted(ndsd);
            for (int ii = 1; ii <= nang * nfre; ++ii) {
                read >> spaux;
            }
        }
        if (c4.itest >= 50) {
            io.write(c4.printf, "(' boundary spectrum ', I3, ' at ', 2F12.4)")
                << ibounc << xlon << xlat;
        }
        xpwam(ibounc) = static_cast<double>(xlon);
        ypwam(ibounc) = static_cast<double>(xlat);
        if (ibounc > 1) {
            const double dx = std::abs(xpwam(ibounc) - xpwam(ibounc - 1));
            if (dx > static_cast<double>(1.E-6F)) {
                // swanpre2.f:4743: minsd, DXWAM the source.
                dxwam = fortran::minss(dx, dxwam);
            }
            const double dy = std::abs(ypwam(ibounc) - ypwam(ibounc - 1));
            if (dy > static_cast<double>(1.E-6F)) {
                // swanpre2.f:4745: minsd, DYWAM the source.
                dywam = fortran::minss(dy, dywam);
            }
        }
        if (s4.kspher == 0 && ibounc == 1 && xlon0 < -900.) {
            xlon0 = static_cast<double>(xlon);
            xlat0 = static_cast<double>(xlat);
        }
    }
    if (c4.itest >= 50) {
        io.write(c4.printf, "(' WAM step sizes: ', 2F12.4)") << dxwam << dywam;
    }
    // swanpre2.f:4759: minsd, DXWAM the source, times 0.01 in single
    // precision.
    const auto eps = static_cast<float>(static_cast<double>(0.01F) * fortran::minss(dywam, dxwam));
    const auto eps_d = static_cast<double>(eps);

    // The boundary points on the segment between each pair of neighbouring
    // locations. SWAN's GOTO 160 runs the inner loop again for ever when it
    // ends with IBNC1 1 and IBNC2 2, that is with one location; the port
    // goes on.
    const auto location = [&](int ibnc, float& xp, float& yp) {
        if (s4.kspher == 0) {
            const auto lendeg = static_cast<double>(s4.lendeg);
            xp = static_cast<float>(
                static_cast<double>(c3.xpc) +
                ((lendeg * math::cos((static_cast<double>(c3.pi) * xlat0) / 180.)) *
                 (xpwam(ibnc) - xlon0)));
            yp = static_cast<float>(static_cast<double>(c3.ypc) + (lendeg * (ypwam(ibnc) - xlat0)));
        } else {
            xp = static_cast<float>(xpwam(ibnc) - static_cast<double>(c2.xoffs));
            yp = static_cast<float>(ypwam(ibnc) - static_cast<double>(c2.yoffs));
        }
    };
    constexpr std::string_view b_pnt = "(' B.pnt', 2I5, 2F14.4, F6.3, ' from ', 2I3)";
    for (int ibnc1 = 1; ibnc1 <= nbounc; ++ibnc1) {
        for (int ibnc2 = ibnc1 + 1; ibnc2 <= nbounc; ++ibnc2) {
            const double dxtest = std::abs(xpwam(ibnc1) - xpwam(ibnc2));
            const double dytest = std::abs(ypwam(ibnc1) - ypwam(ibnc2));
            if (!((dxtest < eps_d && std::abs(dytest - dywam) < eps_d) ||
                  (dytest < eps_d && std::abs(dxtest - dxwam) < eps_d))) {
                continue;
            }
            float xp1 = 0.F;
            float yp1 = 0.F;
            float xp2 = 0.F;
            float yp2 = 0.F;
            location(ibnc1, xp1, yp1);
            location(ibnc2, xp2, yp2);
            const int ibsp1 = c2.nbspec + ibnc1;
            const int ibsp2 = c2.nbspec + ibnc2;
            int iipt1 = 0;
            float rx = xp2 - xp1;
            float ry = yp2 - yp1;
            const float rl2 = (rx * rx) + (ry * ry);
            if (rl2 > 0.F) {
                rx = rx / rl2;
                ry = ry / rl2;
                const float phi = math::atan2(ry, rx);
                const float dphi =
                    fortran::mod((phi - c3.alpc) + (1.25F * c3.pi), 0.5F * c3.pi) - (0.25F * c3.pi);
                if (std::abs(dphi) < 0.1F) {
                    // Each side of the grid, from corner to corner,
                    // counterclockwise from the origin.
                    for (int iside = 1; iside <= 4; ++iside) {
                        int ix1 = 1;
                        int iy1 = 1;
                        int ix2 = c3.mxc;
                        int iy2 = 1;
                        int mip = c3.mxc;
                        if (iside == 2) {
                            ix1 = c3.mxc;
                            iy2 = c3.myc;
                            mip = c3.myc;
                        } else if (iside == 3) {
                            ix1 = c3.mxc;
                            iy1 = c3.myc;
                            ix2 = 1;
                            iy2 = c3.myc;
                        } else if (iside == 4) {
                            iy1 = c3.myc;
                            ix2 = 1;
                            mip = c3.myc;
                        }
                        for (int ip = 1; ip <= mip - 1; ++ip) {
                            const float rr =
                                static_cast<float>(ip - 1) / static_cast<float>(mip - 1);
                            const int ixp = ix1 + fortran::nint(rr * static_cast<float>(ix2 - ix1));
                            const int iyp = iy1 + fortran::nint(rr * static_cast<float>(iy2 - iy1));
                            const int indxgr = kgrpnt(ixp, iyp);
                            if (indxgr <= 1) {
                                continue;
                            }
                            const float xp = xcgrid(ixp, iyp);
                            const float yp = ycgrid(ixp, iyp);
                            const float disxy = std::abs((rx * (yp - yp1)) - (ry * (xp - xp1)));
                            if (!(disxy < 0.1F)) {
                                continue;
                            }
                            float w2 = (rx * (xp - xp1)) + (ry * (yp - yp1));
                            if (!(w2 > -0.001F && w2 < 1.001F)) {
                                continue;
                            }
                            if (w2 < 0.01F) {
                                w2 = 0.F;
                            }
                            if (w2 > 0.99F) {
                                w2 = 1.F;
                            }
                            if (c4.itest >= 80) {
                                io.write(c4.prtest, b_pnt) << ixp << iyp << xp + c2.xoffs
                                                           << yp + c2.yoffs << w2 << ibnc1 << ibnc2;
                            }
                            c2.nbgrpt = c2.nbgrpt + 1;
                            iipt1 = iipt1 + 1;
                            iipt2 = iipt2 + 1;
                            model::Bgpdat bgptmp;
                            bgptmp.bgp(1) = indxgr;
                            bgptmp.bgp(2) = 1;
                            bgptmp.bgp(3) = fortran::nint(1000.F * w2);
                            bgptmp.bgp(4) = ibsp2;
                            bgptmp.bgp(5) = fortran::nint(1000.F * (1.F - w2));
                            bgptmp.bgp(6) = ibsp1;
                            if (!bs.lbgp) {
                                bs.fbgp.assign(1, bgptmp);
                                bs.lbgp = true;
                            } else {
                                bs.fbgp.push_back(bgptmp);
                            }
                            if (s4.nptst > 0) {
                                // The loop runs on SWCOMM4's IPTST.
                                for (s4.iptst = 1; s4.iptst <= s4.nptst; ++s4.iptst) {
                                    if (ixp == xytst((2 * s4.iptst) - 1) + m.m_parall.mxf - 1 &&
                                        iyp == xytst(2 * s4.iptst) + m.m_parall.myf - 1) {
                                        io.write(c4.prtest, b_pnt)
                                            << ixp << iyp << xp + c2.xoffs << yp + c2.yoffs << w2
                                            << ibsp2 << ibsp1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (iipt1 == 0) {
                io.write(c4.printf,
                         "(' Warning: no grid points on interval from ', 2F14.4, ' to ', 2F14.4)")
                    << xp1 + c2.xoffs << yp1 + c2.yoffs << xp2 + c2.xoffs << yp2 + c2.yoffs;
            }
        }
    }
    if (iipt2 == 0) {
        msgerr(m, io, 2, "no grid points on nested boundary");
    }
    if (c4.itest >= 60) {
        io.write(c4.prtest, "(I6, ' boundary locations')") << nbounc;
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
    bfiled(17) = 2;
    if (c4.itest >= 80) {
        fortran::Transfer write = io.write(c4.printf, "(' array BFILED: ', 2I4, 2(/,8I10))");
        write << c2.nbfils << c2.nbspec;
        for (int ii = 1; ii <= 16; ++ii) {
            write << bfiled(ii);
        }
    }

    // Back to the start of the data, past the heading.
    io.rewind(ndsd);
    for (int ihd = 1; ihd <= bfiled(14); ++ihd) {
        if (free) {
            fortran::Character<80> hedlin;
            io.read(ndsd, "(A)") >> hedlin;
            if (c4.itest >= 80) {
                io.write(c4.printf, "(' heading line: ', A)") << hedlin;
            }
        } else {
            io.read_unformatted(ndsd);
        }
    }
}

}  // namespace barracuda::swan
