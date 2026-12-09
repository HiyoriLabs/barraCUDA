// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "boundary/initva.hpp"

#include <cmath>
#include <string>

#include "command/dtreti.hpp"
#include "command/eqcstr.hpp"
#include "command/for.hpp"
#include "command/ignore.hpp"
#include "command/incstr.hpp"
#include "command/inintg.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/sshape.hpp"
#include "service/sintrp.hpp"
#include "service/swbroadc.hpp"

namespace barracuda::swan {

void initva(model::Modules& m, fortran::Io& io, float* ac2_, const float* spcsig_,
            const float* spcdir_, const int* kgrpnt_) {
    static int ient = 0;
    strace(m, io, ient, "INITVA");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    const model::MParall& par = m.m_parall;
    const int nverts = m.swangriddata.nverts;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const auto zero_spectrum = [&](int indx) {
        for (int is = 1; is <= msc; ++is) {
            for (int id = 1; id <= mdc; ++id) {
                ac2(id, is, indx) = 0.F;
            }
        }
    };

    ignore(m, io, "COND");
    bool lerr = false;
    inkeyw(m, io, "STA", "DEF");
    if (keywis(m, io, "PAR")) {
        // initial state defined by wave parameters
        if (c3.mxc <= 0 && c2.optg != 5) {
            msgerr(m, io, 2, "command INIT should follow CGRID");
            lerr = true;
        }
        if (c3.mcgrd <= 1 && nverts <= 0) {
            msgerr(m, io, 2, "command INIT should follow READ BOT or READ UNSTRUC");
            lerr = true;
        }
        c2.icond = 2;
        inreal(m, io, "HSIG", c3.spparm(1), "REQ", 0.F);
        inkeyw(m, io, "STA", "    ");
        if (keywis(m, io, "MEAN")) {
            if (c3.fshape > 0) {
                c3.fshape = -c3.fshape;
            }
        } else if (keywis(m, io, "PEAK")) {
            if (c3.fshape < 0) {
                c3.fshape = -c3.fshape;
            }
        }
        inreal(m, io, "PER", c3.spparm(2), "REQ", 0.F);
        if (c3.spparm(2) <= 0.F) {
            msgerr(m, io, 2, "Period must be >0");
        }
        constexpr const char* fmt11 = "(' Inc. freq. = ',F9.5, A3, F9.5, '=',A7,' freq')";
        if (c3.spparm(2) > c3.pi2 / spcsig(1)) {
            msgerr(m, io, 2, "Inc. freq. lower than lowest spectral freq.");
            io.write(c4.printf, fmt11)
                << 1.F / c3.spparm(2) << " < " << spcsig(1) / c3.pi2 << " lowest";
        }
        if (c3.spparm(2) < c3.pi2 / spcsig(msc)) {
            msgerr(m, io, 2, "Inc. freq. higher than highest spectral freq.");
            io.write(c4.printf, fmt11)
                << 1.F / c3.spparm(2) << " > " << spcsig(msc) / c3.pi2 << "highest";
        }
        inreal(m, io, "DIR", c3.spparm(3), "REQ", 0.F);
        if (c3.dshape == 1) {
            inreal(m, io, "DD", c3.spparm(4), "STA", 30.F);
        } else {
            inreal(m, io, "DD", c3.spparm(4), "STA", 2.F);
        }
        // give boundaries of region where the initial condition applies
        int ix1 = 0;
        int ix2 = 0;
        int iy1 = 0;
        int iy2 = 0;
        if (c2.optg != 5) {
            inintg(m, io, "IX1", ix1, "STA", 0);
            inintg(m, io, "IX2", ix2, "STA", c3.mxc - 1);
            inintg(m, io, "IY1", iy1, "STA", 0);
            inintg(m, io, "IY2", iy2, "STA", c3.myc - 1);
        }
        if (!lerr) {
            sshape(m, io, ac2.at(1, 1, 1), spcsig_, spcdir_, c3.fshape, c3.dshape);
            // copy computed spectrum to all internal grid points
            if (c2.optg != 5) {
                // --- structured grid
                for (int ix = ix1 + 1; ix <= ix2 + 1; ++ix) {
                    for (int iy = iy1 + 1; iy <= iy2 + 1; ++iy) {
                        const int indx = kgrpnt(ix, iy);
                        if (indx > 1) {
                            sintrp(m, io, 1.F, 0.F, ac2.at(1, 1, 1), ac2.at(1, 1, 1),
                                   ac2.at(1, 1, indx), spcdir_, spcsig_);
                        }
                    }
                }
                // reset action density AC2(*,*,1) to 0
                for (int id = 1; id <= mdc; ++id) {
                    for (int is = 1; is <= msc; ++is) {
                        ac2(id, is, 1) = 0.F;
                    }
                }
            } else {
                // --- unstructured grid
                for (int k = 2; k <= nverts; ++k) {
                    sintrp(m, io, 1.F, 0.F, ac2.at(1, 1, 1), ac2.at(1, 1, 1), ac2.at(1, 1, k),
                           spcdir_, spcsig_);
                }
            }
        }
    } else if (keywis(m, io, "ZERO")) {
        // zero initial state; MCGRD is nverts on an unstructured grid
        for (int indx = 1; indx <= c3.mcgrd; ++indx) {
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    ac2(id, is, indx) = 0.F;
                }
            }
        }
        c2.icond = 3;
    } else if (keywis(m, io, "HOTS") || keywis(m, io, "REST")) {
        int iid = 0;
        int iunitac = 0;
        fortran::Array<float, 1> actmp({mdc}, 0.F);
        fortran::Array<float, 1> dirtmp({mdc});
        for (int id = 1; id <= mdc; ++id) {
            dirtmp(id) = spcdir(id, 1);
        }
        // SWAN leaves ACLOC undefined on a node other than the master, which
        // then copies it into AC2; the serial build has no such node.
        fortran::Array<float, 2> acloc({mdc, msc});
        // initialize using spectra from a HOTFILE
        if (c3.mxc <= 0 && c2.optg != 5) {
            msgerr(m, io, 2, "command INIT should follow CGRID");
        }
        if (c3.mcgrd <= 1 && nverts <= 0) {
            msgerr(m, io, 2, "command INIT should follow READ BOT or READ UNSTRUC");
        }
        c2.icond = 4;
        inkeyw(m, io, "STA", "MULT");
        // After another keyword SWAN leaves SINGLEHOT, JXMAX and JYMAX
        // undefined; the port takes one file of no points.
        bool singlehot = false;
        int jxmax = 0;
        int jymax = 0;
        if (keywis(m, io, "SING")) {
            singlehot = true;
            jxmax = par.mxcgl;
            jymax = par.mycgl;
            ignore(m, io, "SING");
        } else if (keywis(m, io, "MULT")) {
            singlehot = false;
            jxmax = c3.mxc;
            jymax = c3.myc;
            ignore(m, io, "MULT");
        }
        int nptot = jxmax * jymax;
        if (c2.optg == 5) {
            nptot = nverts;
        }
        auto& filenm = m.ocpcomm2.filenm;
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        // --- append node number to FILENM in case of parallel computing
        if (par.parll && !singlehot) {
            const int ilpos = fortran::index(filenm.view(), " ") - 1;
            fortran::write_internal(filenm.span(ilpos + 1, ilpos + 4), "('-',I3.3)") << par.inode;
        }
        int nref = 0;
        int iostat = 0;
        int iiopt = 0;
        const std::string differs = "grid on hotstart file differs from one in CGRID command";
        // Whether point (jx, jy) of the file lies in this node's part of the
        // grid, and its indices (ix, iy) there.
        const auto locate = [&](int jx, int jy, int& ix, int& iy) {
            ix = singlehot ? jx - par.mxf + 1 : jx;
            iy = singlehot ? jy - par.myf + 1 : jy;
            return !(singlehot && (par.mxf > jx || par.mxl < jx || par.myf > jy || par.myl < jy));
        };
        // SWAN also reads KGRPNT(IX,IY) for a point outside this node's part,
        // where IX or IY can lie outside KGRPNT's bounds, and then never uses
        // the value.
        const auto point_index = [&](bool ptnsubgrd, int ix, int iy) {
            return ptnsubgrd ? kgrpnt(ix, iy) : 0;
        };
        // DIRTMP holds MDC directions; SWAN stores more past its end. The
        // port reads them all and keeps the first MDC.
        const auto direction = [&](fortran::Transfer& read, int ip) {
            float dir = 0.F;
            read >> dir;
            if (ip <= mdc) {
                dirtmp(ip) = dir;
            }
        };
        const auto first_direction = [&] {
            if (std::abs(((dirtmp(1) * c3.pi) / 180.F) - spcdir(1, 1)) > 0.5F * c3.ddir) {
                iid = fortran::nint((static_cast<float>(mdc) * (dirtmp(1) - c3.alpc)) / 360.F);
            }
        };

        inkeyw(m, io, "STA", "FREE");
        if (keywis(m, io, "UNF") || keywis(m, io, "BIN")) {
            for_(m, io, nref, filenm, "OU", iostat);
            if (stpnow(m, io)) {
                return;
            }
            const auto record = [&] { return io.read_unformatted(nref); };
            fortran::Character<20> rvertxt;
            fortran::Character<16> rprojid;
            fortran::Character<4> rprojnr;
            fortran::Character<20> rchtime;
            record() >> rvertxt;
            record() >> rprojid >> rprojnr;
            int istat = 0;
            record() >> istat;
            if (istat == 1) {
                record() >> iiopt;
                if (c4.itest >= 50) {
                    io.write(c4.prtest, "(' time coding option:', I2)") << iiopt;
                }
                // in stationary mode, warning
                if (c3.nstatm == 0) {
                    msgerr(m, io, 1, "Time info in hotfile ignored");
                }
            } else {
                iiopt = -1;
                if (c3.nstatm == 1) {
                    msgerr(m, io, 1, "No time info in hotfile");
                }
            }
            int ioptg = 0;
            record() >> ioptg;
            if (ioptg != c2.optg) {
                msgerr(m, io, 2, differs);
                io.write(c4.printf, "(1X, 'gridtype = ',I1, ' gridtype on file = ',I1)")
                    << c2.optg << ioptg;
            }
            int numpts = 0;
            record() >> numpts;
            if (numpts != nptot) {
                msgerr(m, io, 2, differs);
                io.write(c4.printf, "(1X, I8, ' points in comp.grid; on file:', I8)")
                    << nptot << numpts;
            }
            if (c4.itest >= 50) {
                io.write(c4.prtest, "(1X, I8, '  output locations')") << numpts;
            }
            for (int ip = 1; ip <= numpts; ++ip) {
                float xx = 0.F;
                float yy = 0.F;
                record() >> xx >> yy;
            }
            int numfre = 0;
            record() >> numfre;
            if (numfre != msc) {
                msgerr(m, io, 2, differs);
            }
            if (c4.itest >= 50) {
                io.write(c4.prtest, "(1X, I6, '  frequencies')") << numfre;
            }
            for (int ip = 1; ip <= numfre; ++ip) {
                float ff = 0.F;
                record() >> ff;
            }
            int numdir = 0;
            record() >> numdir;
            if (numdir != mdc) {
                msgerr(m, io, 2, differs);
            }
            if (c4.itest >= 50) {
                io.write(c4.prtest, "(1X, I6, '  directions')") << numdir;
            }
            for (int ip = 1; ip <= numdir; ++ip) {
                fortran::Transfer read = record();
                direction(read, ip);
            }
            first_direction();

            // reading of heading is completed, read time if nonstationary
            if (iiopt >= 0) {
                record() >> rchtime;
                dtreti(m, io, rchtime.view(), iiopt, m.timecomm.timco);
                io.write(c4.printf, "(' initial condition read for time: ', A)") << rchtime;
            }

            if (c2.optg != 5) {
                // --- structured grid
                // Undefined in SWAN on a node other than the master until the
                // file gives it; the serial build has no such node.
                int iindx = 0;
                for (int jx = 1; jx <= jxmax; ++jx) {
                    for (int jy = 1; jy <= jymax; ++jy) {
                        int ix = 0;
                        int iy = 0;
                        const bool ptnsubgrd = locate(jx, jy, ix, iy);
                        if (singlehot) {
                            if (par.iammaster) {
                                record() >> iindx;
                            }
                            swbroadc(m, io, &iindx, 1, par.swint);
                        } else {
                            record() >> iindx;
                        }
                        const int indx = point_index(ptnsubgrd, ix, iy);
                        if (indx == 1 && ptnsubgrd) {
                            if (iindx != 1) {
                                msgerr(m, io, 2, "valid spectrum for non-existing grid point");
                                io.write(c4.printf, "*") << ix - 1 << iy - 1;
                            }
                        } else if (iindx == 1) {
                            if (ptnsubgrd) {
                                zero_spectrum(indx);
                                if (c4.itest >= 150) {
                                    io.write(c4.prtest,
                                             "(' zero spectrum or no data for point:', 2I4)")
                                        << ix - 1 << iy - 1;
                                }
                            }
                        } else if (singlehot) {
                            if (par.iammaster) {
                                fortran::Transfer read = record();
                                for (int is = 1; is <= msc; ++is) {
                                    for (int id = 1; id <= mdc; ++id) {
                                        read >> acloc(id, is);
                                    }
                                }
                            }
                            swbroadc(m, io, acloc.data(), mdc * msc, par.swreal);
                            if (ptnsubgrd) {
                                for (int is = 1; is <= msc; ++is) {
                                    for (int id = 1; id <= mdc; ++id) {
                                        ac2(id, is, indx) = acloc(id, is);
                                    }
                                }
                            }
                        } else {
                            fortran::Transfer read = record();
                            for (int is = 1; is <= msc; ++is) {
                                for (int id = 1; id <= mdc; ++id) {
                                    read >> ac2(id, is, indx);
                                }
                            }
                        }
                    }
                }
            } else {
                // --- unstructured grids
                for (int k = 1; k <= nverts; ++k) {
                    fortran::Transfer read = record();
                    for (int is = 1; is <= msc; ++is) {
                        for (int id = 1; id <= mdc; ++id) {
                            read >> ac2(id, is, k);
                        }
                    }
                }
            }
        } else {
            ignore(m, io, "FREE");
            for_(m, io, nref, filenm, "OF", iostat);
            if (stpnow(m, io)) {
                return;
            }
            fortran::Character<80> rline;
            const auto read_line = [&] { io.read(nref, "(A)") >> rline; };
            const auto read_value = [&](auto& value) { io.read(nref, "*") >> value; };
            read_line();
            if (!fortran::equal(rline.substr(1, 4), "SWAN")) {
                msgerr(m, io, 3, filenm.str() + " is not a correct hotstart file");
            }
            // Label 110: comment lines are skipped.
            do {
                read_line();
            } while (rline(1) == m.ocpcomm1.comid(1) || rline(1) == '!');
            if (eqcstr(m, io, rline.view(), "TIME")) {
                read_value(iiopt);
                if (c4.itest >= 50) {
                    io.write(c4.prtest, "(' time coding option:', I2)") << iiopt;
                }
                read_line();
                // in stationary mode, warning
                if (c3.nstatm == 0) {
                    msgerr(m, io, 1, "Time info in hotfile ignored");
                }
            } else {
                iiopt = -1;
                if (c3.nstatm == 1) {
                    msgerr(m, io, 1, "No time info in hotfile");
                }
            }
            if (eqcstr(m, io, rline.view(), "LOCA") || eqcstr(m, io, rline.view(), "LONLAT")) {
                int numpts = 0;
                read_value(numpts);
                if (numpts != nptot) {
                    msgerr(m, io, 2, differs);
                    io.write(c4.printf, "(1X, I8, ' points in comp.grid; on file:', I8)")
                        << nptot << numpts;
                }
                if (c4.itest >= 50) {
                    io.write(c4.prtest, "(1X, I8, '  output locations')") << numpts;
                }
                for (int ip = 1; ip <= numpts; ++ip) {
                    io.read(nref, "*").finish();
                }
                read_line();
            }
            if (eqcstr(m, io, rline.substr(2, 5), "FREQ")) {
                int numfre = 0;
                read_value(numfre);
                if (numfre != msc) {
                    msgerr(m, io, 2, differs);
                }
                if (c4.itest >= 50) {
                    io.write(c4.prtest, "(1X, I6, '  frequencies')") << numfre;
                }
                for (int ip = 1; ip <= numfre; ++ip) {
                    io.read(nref, "*").finish();
                }
                read_line();
            }
            if (eqcstr(m, io, rline.substr(2, 4), "DIR")) {
                int numdir = 0;
                read_value(numdir);
                if (numdir != mdc) {
                    msgerr(m, io, 2, differs);
                }
                if (c4.itest >= 50) {
                    io.write(c4.prtest, "(1X, I6, '  directions')") << numdir;
                }
                for (int ip = 1; ip <= numdir; ++ip) {
                    fortran::Transfer read = io.read(nref, "*");
                    direction(read, ip);
                }
                first_direction();
                read_line();
            }
            int nqua = 0;
            read_value(nqua);
            if (nqua != 1) {
                msgerr(m, io, 2, "NQUA>1: incorrect hotstart file");
            }
            read_line();
            if (c4.itest >= 50) {
                io.write(c4.prtest, "(1X, 'quantity: ', A)") << rline;
            }
            read_line();
            if (eqcstr(m, io, rline.substr(3, 3), "S")) {
                iunitac = 1;
            }
            read_line();

            // reading of heading is completed, read time if nonstationary
            if (iiopt >= 0) {
                read_line();
                dtreti(m, io, rline.substr(1, 18), iiopt, m.timecomm.timco);
                io.write(c4.printf, "(' initial condition read for time: ', A)")
                    << rline.substr(1, 18);
            }

            // The spectrum of point indx after its FACTOR line, unless
            // ptnsubgrd is false; directions are shifted by IID and wrap
            // round as wrap does.
            const auto read_spectrum = [&](int indx, bool ptnsubgrd, auto wrap) {
                // first determine factor
                float afac = 0.F;
                read_value(afac);
                // multiply with factor to account for transition from
                // energy/Hz/degr to energy/(2*pi rad/s)/rad
                afac = (afac * 90.F) / (c3.pi * c3.pi);
                for (int is = 1; is <= msc; ++is) {
                    const float afac1 = afac / spcsig(is);
                    // Read spectral energy densities from file
                    {
                        fortran::Transfer read = io.read(nref, "*");
                        for (int id = 1; id <= mdc; ++id) {
                            read >> actmp(id);
                        }
                    }
                    if (!ptnsubgrd) {
                        continue;
                    }
                    if (iunitac == 1) {
                        for (int id = 1; id <= mdc; ++id) {
                            const int j = wrap((iid - 1) + id, mdc) + 1;
                            ac2(j, is, indx) = afac * actmp(id);
                        }
                    } else {
                        for (int id = 1; id <= mdc; ++id) {
                            const int j = wrap((iid - 1) + id, mdc) + 1;
                            ac2(j, is, indx) = afac1 * actmp(id);
                        }
                    }
                }
                return afac;
            };
            const auto no_spectrum = [&] {
                return eqcstr(m, io, rline.view(), "NODATA") || eqcstr(m, io, rline.view(), "ZERO");
            };

            if (c2.optg != 5) {
                // --- structured grid
                for (int jx = 1; jx <= jxmax; ++jx) {
                    for (int jy = 1; jy <= jymax; ++jy) {
                        int ix = 0;
                        int iy = 0;
                        const bool ptnsubgrd = locate(jx, jy, ix, iy);
                        read_line();
                        const int indx = point_index(ptnsubgrd, ix, iy);
                        if (indx == 1 && ptnsubgrd) {
                            if (!fortran::equal(rline.substr(1, 6), "NODATA")) {
                                msgerr(m, io, 2, "valid spectrum for non-existing grid point");
                                io.write(c4.printf, "*") << ix - 1 << iy - 1;
                            }
                        } else if (no_spectrum()) {
                            if (ptnsubgrd) {
                                zero_spectrum(indx);
                                if (c4.itest >= 150) {
                                    io.write(c4.prtest,
                                             "(' zero spectrum or no data for point:', 2I4)")
                                        << ix - 1 << iy - 1;
                                }
                            }
                        } else {
                            const float afac = read_spectrum(indx, ptnsubgrd, [](int a, int p) {
                                return fortran::modulo(a, p);
                            });
                            if (c4.itest >= 150) {
                                io.write(c4.prtest,
                                         "(' spectrum in point:', 2I4,'  factor=', E12.4)")
                                    << ix - 1 << iy - 1 << afac;
                            }
                        }
                    }
                }
            } else {
                // --- unstructured grids
                for (int k = 1; k <= nverts; ++k) {
                    read_line();
                    if (no_spectrum()) {
                        zero_spectrum(k);
                        if (c4.itest >= 150) {
                            io.write(c4.prtest, "(' zero spectrum or no data for vertex:', I6)")
                                << k;
                        }
                    } else {
                        const float afac =
                            read_spectrum(k, true, [](int a, int p) { return fortran::mod(a, p); });
                        if (c4.itest >= 150) {
                            io.write(c4.prtest, "(' spectrum in vertex:', I6, '  factor=', E12.4)")
                                << k << afac;
                        }
                    }
                }
            }
        }
        io.close(nref);
    } else {
        // default initial wave state, will be computed later by subr SWINCO
        ignore(m, io, "DEF");
        c2.icond = 1;
    }
}

}  // namespace barracuda::swan
