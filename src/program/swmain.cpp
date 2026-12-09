// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn, SUBROUTINE SWMAIN, without the lines marked !TIMG,
// !ADC, !COH and !METIS.

#include "program/swmain.hpp"

#include <array>
#include <cstddef>
#include <new>
#include <string>

#include "boundary/snexti.hpp"
#include "boundary/swinco.hpp"
#include "boundary/swrbc.hpp"
#include "command/dttiwr.hpp"
#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "command/swinit.hpp"
#include "command/swread.hpp"
#include "command/swsync.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/unported.hpp"
#include "grid/numstr.hpp"
#include "grid/swanprepcomp.hpp"
#include "grid/swprep.hpp"
#include "grid/txpbla.hpp"
#include "output/swoutp.hpp"
#include "physics/swanieminitig.hpp"
#include "physics/swaniemmeanwav.hpp"
#include "physics/swaniemncalc.hpp"
#include "physics/swaniemsrfbeat.hpp"
#include "physics/swbrbot.hpp"
#include "physics/swfbxy.hpp"
#include "physics/swqcinit.hpp"
#include "program/errchk.hpp"
#include "program/swclme.hpp"
#include "service/hsobnd.hpp"
#include "solver/swancompunstruc.hpp"
#include "solver/swanvertlist.hpp"
#include "solver/swcomp.hpp"

namespace barracuda::swan {

namespace {

// gfortran's STAT value for a failed ALLOCATE (LIBERROR_ALLOCATION).
constexpr int kAllocationFailure = 5014;

// ALLOCATE (A(bounds), STAT=ISTAT): the value of ISTAT.
template <typename T, std::size_t Rank>
int allocate_stat(fortran::Array<T, Rank>& a, const std::array<fortran::Bounds, Rank>& bounds) {
    try {
        a.allocate(bounds);
    } catch (const std::bad_alloc&) {
        return kAllocationFailure;
    }
    return 0;
}

// FORMAT 6011, which both error-level messages use.
constexpr const char* kFormat6011 =
    "(' ** To ignore this error, change [maxerr] with the',' SET command')";

}  // namespace

void swmain(model::Modules& m, fortran::Io& io, const Clock& clock, const Solver& solver) {
    model::Ocpcomm2& o2 = m.ocpcomm2;
    model::Ocpcomm4& o4 = m.ocpcomm4;
    model::Swcomm1& c1 = m.swcomm1;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    const model::Swcomm4& c4 = m.swcomm4;
    model::Timecomm& tc = m.timecomm;
    model::OutpData& od = m.outp_data;
    model::MGenarr& g = m.m_genarr;
    const model::MParall& par = m.m_parall;

    int iunit = 0;
    int iostat = 0;
    int it0 = 0;
    int savite = 0;
    int ilen = 0;
    fortran::Character<4> comput;
    bool lopen = false;

    fortran::Array<int, 1> cross;
    fortran::Array<int, 1> bgridp;
    fortran::Array<float, 4> bspecs;
    fortran::Array<float, 3> ac1;
    fortran::Array<float, 2> compda;

    fortran::Array<float, 1> blknd;
    fortran::Array<float, 1> blkndc;
    fortran::Array<double, 1> ourqt;

    // --- initialize various data

    o4.leverr = 0;
    o4.maxerr = 1;
    o4.itrace = 0;
    int inerr = 0;
    int istat = 0;

    swinit(m, io, clock, inerr);
    if (inerr > 0) {
        return;
    }
    if (stpnow(m, io)) {
        return;
    }

    comput = "    ";
    c3.runmade = false;

    // --- repeat

    while (true) {
        // --- read and process user commands

        swread(m, io, comput.span());
        if (stpnow(m, io)) {
            return;
        }

        // --- if last command was STOP then exit from repeat

        if (comput == "STOP") {
            iunit = 0;
            iostat = 0;
            o2.filenm = "norm_end";
            for_(m, io, iunit, o2.filenm, "UF", iostat);
            io.write(iunit, "*") << " Normal end of run " << o2.projnr;
            break;  // GOTO 900
        }

        // --- surfbeat: initialize variables and arrays for 2nd COMPUTE

        if (m.swaniem.ntf > 0) {
            swanieminitig(m, io);
        }

        // --- allocate some arrays meant for computation

        if (c3.numobs > 0) {
            if (c2.optg != 5) {
                // structured grid
                ilen = 2 * c3.mcgrd;
            } else {
                // unstructured grid
                ilen = m.swangriddata.nfaces;
            }
            if (!cross.allocated()) {
                cross.allocate({ilen});
            }
        } else {
            if (!cross.allocated()) {
                cross.allocate({0});
            }
        }
        if (m.m_bndspec.alobnd && bspecs.allocated()) {
            bspecs.deallocate();
        }
        if (!bspecs.allocated()) {
            bspecs.allocate({c3.mdc, c3.msc, c2.nbspec, 2});
        }
        if (m.m_bndspec.alobnd && bgridp.allocated()) {
            bgridp.deallocate();
        }
        if (!bgridp.allocated()) {
            bgridp.allocate({static_cast<fortran::Index>(6 * c2.nbgrpt)});
        }

        // --- do some preparations before computation

        swprep(m, io, bspecs.data(), bgridp.data(), cross.data(), g.xcgrid.data(), g.ycgrid.data(),
               g.kgrpnt.data(), g.kgrbnd.data(), g.spcdir.data(), g.spcsig.data());
        if (c2.optg == 5) {
            swanprepcomp(m, io, cross.data());
        }
        if (stpnow(m, io)) {
            return;
        }
        m.m_bndspec.alobnd = false;

        // --- check all possible flags and if necessary change
        //     if option is not correct

        errchk(m, io);
        if (stpnow(m, io)) {
            return;
        }

        // --- compute mean depths and bottom spectra
        //     in case of Bragg scattering
        if (c3.ibrag != 0) {
            swbrbot(m, io);
        }
        if (stpnow(m, io)) {
            return;
        }

        // --- initialisation of necessary grids for depth,
        //     current, wind and friction

        if (c3.alocmp && compda.allocated()) {
            compda.deallocate();
        }
        if (!compda.allocated()) {
            istat = allocate_stat(compda, {c3.mcgrd, c3.mcmvar});
            compda.fill(0.F);
            c3.alocmp = false;
        }
        if (istat != 0) {
            const fortran::Character<20> chars = numstr(istat, model::Ocpcomm4::rnan, "(I6)");
            int if1 = 0;
            int il1 = 0;
            txpbla(chars.view(), if1, il1);
            const fortran::Character<80> msgstr(
                "Allocation problem: array COMPDA and return code is " +
                std::string(chars.substr(if1, il1)));
            msgerr(m, io, 4, msgstr.view());
            return;
        }

        swrbc(m, io, compda.data());

        if (c3.ibrag != 0) {
            // arrays dpmean and botspc are temporary, can be de-allocated
            if (m.swanbraggscat.dpmean.allocated()) {
                m.swanbraggscat.dpmean.deallocate();
            }
            if (m.swanbraggscat.botspc.allocated()) {
                m.swanbraggscat.botspc.deallocate();
            }

            // --- compute bed elevation spectrum at wave number difference
            //     for the whole computational grid
            if (c3.ibrag == 1) {
                swfbxy(m, io, &compda(1, c3.jdp2), &compda(1, c3.jmudl2), g.spcsig.data(),
                       g.spcdir.data());
            }
            if (stpnow(m, io)) {
                return;
            }
        }

        // --- setup a vertex list

        if (c2.optg == 5) {
            swanvertlist(m, io, compda.data());
        }

        // --- allocate AC1 in case of non-stationary situation or in case
        //     of using the S&L scheme

        if ((c3.nstatm == 1 && c3.mxitns > 1) || c4.propsc == 3) {
            if (!ac1.allocated()) {
                istat = allocate_stat(ac1, {c3.mdc, c3.msc, c3.mcgrd});
            } else if (ac1.size() == 0) {
                ac1.deallocate();
                istat = allocate_stat(ac1, {c3.mdc, c3.msc, c3.mcgrd});
            }
            if (istat != 0) {
                const fortran::Character<20> chars = numstr(istat, model::Ocpcomm4::rnan, "(I6)");
                int if1 = 0;
                int il1 = 0;
                txpbla(chars.view(), if1, il1);
                const fortran::Character<80> msgstr(
                    "Allocation problem: array AC1 and return code is " +
                    std::string(chars.substr(if1, il1)));
                msgerr(m, io, 4, msgstr.view());
                return;
            }
            ac1.fill(0.F);
        } else {
            if (!ac1.allocated()) {
                ac1.allocate({0, 0, 0});
            }
        }

        if (o4.leverr > o4.maxerr) {
            io.write(o4.printf, "(' ** No start of computation because of error level:',I3)")
                << o4.leverr;
            if (o4.leverr < 4) {
                io.write(o4.printf, kFormat6011);
            }

        } else {
            if (o4.itest >= 40) {
                if (c3.nstatc == 1) {
                    io.write(o4.printf, R"((" Type of computation: dynamic"))");
                } else {
                    if (c3.oned) {
                        io.write(o4.printf, R"((" Type of computation: static 1-D"))");
                    } else {
                        io.write(o4.printf, R"((" Type of computation: static 2-D"))");
                    }
                }
            }

            if (c3.nstatc == 1) {
                it0 = 0;
                if (c2.icond == 1) {
                    // --- compute default initial conditions

                    swinco(m, io, g.ac2.data(), compda.data(), g.xcgrid.data(), g.ycgrid.data(),
                           g.kgrpnt.data(), g.spcdir.data(), g.spcsig.data(), g.xytst.data());

                    // --- reset ICOND to prevent second computation of
                    //     initial condition
                    c2.icond = 0;
                }
            } else {
                it0 = 1;
            }

            // --- synchronize nodes

            swsync(m, io);
            if (stpnow(m, io)) {
                return;
            }

            // --- loop over time steps

            for (int it = it0; it <= c3.mtc; ++it) {
                if (o4.leverr > o4.maxerr) {
                    io.write(o4.printf,
                             "(' ** No continuation of computation because ',"
                             "'of error level:',I3)")
                        << o4.leverr;
                    if (o4.leverr < 4) {
                        io.write(o4.printf, kFormat6011);
                    }
                    break;  // EXIT
                }

                // --- synchronize nodes

                swsync(m, io);
                if (stpnow(m, io)) {
                    return;
                }

                // --- update boundary conditions and input fields

                snexti(m, io, bspecs.data(), bgridp.data(), compda.data(), ac1.data(), g.ac2.data(),
                       g.spcsig.data(), g.spcdir.data(), g.xcgrid.data(), g.ycgrid.data(),
                       g.kgrpnt.data(), g.xytst.data(), g.depth.data(), g.wlevl.data(),
                       g.fric.data(), g.uxb.data(), g.uyb.data(), g.nplaf.data(), g.turbf.data(),
                       g.mudlf.data(), g.wxi.data(), g.aicef.data(), g.hicef.data(), g.hssf.data(),
                       g.tssf.data(), g.dssf.data(), g.wyi.data());
                if (stpnow(m, io)) {
                    return;
                }

                // --- initialize quasi-coherent modelling framework
                //     note: data of incident spectrum is required

                if (c3.iqcm != 0 && it == it0) {
                    solver.backend->admit_quasi_coherent(m, false);
                    swqcinit(m, io, bgridp.data(), compda.data());
                }
                if (stpnow(m, io)) {
                    return;
                }

                // --- synchronize nodes

                swsync(m, io);
                if (stpnow(m, io)) {
                    return;
                }

                if (comput != "NOCO" && it > 0) {
                    savite = o4.itest;
                    if (c4.icotes > o4.itest) {
                        o4.itest = c4.icotes;
                    }

                    // --- compute action density for current time step

                    if (c2.optg != 5) {
                        // structured grid
                        swcomp(m, io, solver, ac1.data(), g.ac2.data(), compda.data(),
                               g.spcdir.data(), g.spcsig.data(), g.xytst.data(), it,
                               g.kgrpnt.data(), g.xcgrid.data(), g.ycgrid.data(), cross.data());
                    } else {
                        // unstructured grid
                        swancompunstruc(m, io, solver, g.ac2.data(), ac1.data(), compda.data(),
                                        g.spcsig.data(), g.spcdir.data(), g.xytst.data(),
                                        cross.data(), it);
                    }
                    if (stpnow(m, io)) {
                        return;
                    }

                    // --- set ICOND=4 for stationary computation, for next
                    //     (stationary) COMPUTE command
                    c2.icond = 4;

                    // --- check whether computed significant wave height at
                    //     boundary differs from prescribed value given in
                    //     boundary command values of incident Hs

                    if (c3.bndchk) {
                        hsobnd(m, io, g.ac2.data(), g.spcsig.data(), compda.at(1, c3.jhsibc),
                               g.kgrpnt.data());
                    }

                    // --- compute surfbeat based on IEM, if appropriate

                    if (c3.lsrfb && m.swaniem.ntf < 0) {
                        swaniemmeanwav(m, io, g.ac2.data(), compda.at(1, c3.jhsibc),
                                       g.spcsig.data(), g.kgrpnt.data(), compda.at(1, c3.jhs));
                        swaniemncalc(m, io);
                        if (stpnow(m, io)) {
                            return;
                        }
                        swaniemsrfbeat(m, io, compda.at(1, c3.jhs), g.ac2.data(),
                                       compda.at(1, c3.jdp2), g.spcdir.data(), g.spcsig.data(),
                                       g.kgrpnt.data());
                    }

                    o4.itest = savite;
                }

                if (it == it0 && !ourqt.allocated()) {
                    ourqt.allocate({model::OutpData::max_outp_req});
                    ourqt.fill(-9999.);
                }

                savite = o4.itest;
                if (c4.ioutes > o4.itest) {
                    o4.itest = c4.ioutes;
                }

                // --- synchronize nodes

                swsync(m, io);
                if (stpnow(m, io)) {
                    return;
                }

                // --- carry out the output requests

                swoutp(m, io, g.ac2.data(), g.spcsig.data(), g.spcdir.data(), compda.data(),
                       g.xytst.data(), g.kgrpnt.data(), g.xcgrid.data(), g.ycgrid.data(),
                       ourqt.data());
                if (stpnow(m, io)) {
                    return;
                }

                if (c1.errpts > 0) {
                    io.rewind(c1.errpts);
                }
                o4.itest = savite;

                // --- update time

                if (c3.nstatc == 1) {
                    if (it < c3.mtc) {
                        tc.timco = tc.timco + tc.dt;
                        c1.chtime = dttiwr(m, io, o4.itmopt, tc.timco);
                        io.write(o4.printf, "(' Time of computation ->  ',A,' in sec:', F12.0)")
                            << c1.chtime << tc.timco;
                    }
                }
            }

            if (o4.leverr > o4.maxerr) {
                break;  // GOTO 900
            }
        }
    }

    // 900 CONTINUE

    // finalize PVD collection files

    for (int irq = 1; irq <= model::OutpData::max_outp_req; ++irq) {
        const int upvd = od.upvdf(irq);
        if (upvd > 0) {
            io.write(upvd, "(A)") << od.pvdlin3.trimmed();
            io.write(upvd, "(A)") << od.pvdlin4.trimmed();
        }
    }

    for (iunit = 1; iunit <= o4.hiopen; ++iunit) {
        const fortran::Inquiry inquiry = io.inquire_unit(iunit);
        lopen = inquiry.opened;
        if (inquiry.named) {
            o2.filenm = inquiry.name;
        }
        if (lopen && iunit != o4.printf && o2.filenm != "CONOUT$" && o2.filenm != "CONIN$") {
            io.close(iunit);
        }
    }

    // --- collect contents of individual process files for
    //     output requests in case of parallel computation

    swsync(m, io);
    if (par.parll) {
        if (c2.optg != 5) {
            blknd.allocate({static_cast<fortran::Index>(c3.mxc * c3.myc)});
            blknd.fill(static_cast<float>(par.inode));
        }
        if (par.iammaster) {
            blkndc.allocate({static_cast<fortran::Index>(par.mxcgl * par.mycgl)});
            blkndc.fill(0.F);
        }
        if (c2.optg != 5) {
            // CALL SWCOLLECT ( BLKNDC, BLKND, .TRUE. )
            fortran::unported("SWCOLLECT");
            if (stpnow(m, io)) {
                return;
            }
        }
        if (par.iammaster) {
            // CALL SWCOLOUT ( OURQT, BLKNDC )
            fortran::unported("SWCOLOUT");
            blkndc.deallocate();
        }
    }

    lopen = io.inquire_unit(o4.printf).opened;
    if (lopen) {
        io.close(o4.printf);
    }

    // --- deallocate all allocated arrays

    if (ac1.allocated()) {
        ac1.deallocate();
    }
    if (bgridp.allocated()) {
        bgridp.deallocate();
    }
    if (bspecs.allocated()) {
        bspecs.deallocate();
    }
    if (compda.allocated()) {
        compda.deallocate();
    }
    if (cross.allocated()) {
        cross.deallocate();
    }
    if (ourqt.allocated()) {
        ourqt.deallocate();
    }
    if (blknd.allocated()) {
        blknd.deallocate();
    }
    swclme(m);
}

}  // namespace barracuda::swan
