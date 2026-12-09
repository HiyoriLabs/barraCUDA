// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "grid/swprep.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/numstr.hpp"
#include "grid/sprcon.hpp"
#include "grid/sshape.hpp"
#include "grid/swobst.hpp"
#include "grid/txpbla.hpp"
#include "mathlib/math.hpp"
#include "service/degcnv.hpp"

namespace barracuda::swan {
namespace {

// gfortran's STAT value for a failed ALLOCATE (LIBERROR_ALLOCATION).
constexpr int kAllocationFailure = 5014;

// The output quantities whose unit is W/m2 when INRHOG is 1 (IUNT).
constexpr std::array<int, 20> kIunt = {7,  9,  54, 55, 56, 57, 60, 61, 62, 63,
                                       64, 65, 66, 67, 68, 69, 72, 73, 74, 75};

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

// The number of nodes DO II = 1, N visits as it walks a list from its head,
// exiting at the node with no NEXT.
std::size_t walked(std::size_t nodes, int n) {
    return n > 0 ? std::min(nodes, static_cast<std::size_t>(n)) : 0;
}

}  // namespace

void swprep(model::Modules& m, fortran::Io& io, float* bspecs_, int* bgridp_, int* cross_,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* kgrbnd_,
            const float* spcdir_, const float* spcsig_) {
    static int ient = 0;
    strace(m, io, ient, "SWPREP");
    model::Swcomm1& c1 = m.swcomm1;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MParall& p = m.m_parall;
    model::MSnl3& s3 = m.m_snl3;
    model::MDiffr& df = m.m_diffr;
    model::SwanGriddata& gd = m.swangriddata;
    std::vector<model::Obstdat>& fobstac = m.m_obsta.fobstac;
    const std::vector<model::Bgpdat>& fbgp = m.m_bndspec.fbgp;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;
    // The dummy arrays take their bounds from MXC, MYC, MCGRD and NBGRPT on
    // entry.
    const fortran::ArrayView<float, 4> bspecs(bspecs_, {c3.mdc, c3.msc, c2.nbspec, 2});
    const fortran::ArrayView<int, 1> bgridp(bgridp_, {static_cast<fortran::Index>(6 * c2.nbgrpt)});
    const fortran::ArrayView<int, 2> cross(cross_, {2, c3.mcgrd});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});

    if (itest >= 100) {
        io.write(prtest, "*") << " BNAUT after SWREAD = " << c3.bnaut;
    }

    // coefficients for transformation from user coordinates to comp. coord.
    c3.cospc = math::cos(c3.alpc);
    c3.sinpc = math::sin(c3.alpc);
    c3.xcp = (-(c3.xpc * c3.cospc)) - (c3.ypc * c3.sinpc);
    c3.ycp = (c3.xpc * c3.sinpc) - (c3.ypc * c3.cospc);
    c3.alcp = -c3.alpc;

    // wind direction w.r.t. computational grid
    float altmp = c3.wdip / c3.pi2;
    c3.wdic = c3.pi2 * (altmp - static_cast<float>(fortran::nint(altmp)));

    if (c3.mxc <= 0 && c2.optg != 5) {
        msgerr(m, io, 3, "no valid computational grid; check command CGRID");
    }
    if (c3.mcgrd <= 1 && gd.nverts <= 0) {
        msgerr(m, io, 3, "no valid comp. grid; check command READ BOT or READ UNSTRU");
    }

    if (c2.leds(1) == 0) {
        msgerr(m, io, 3, "Bottom grid not defined");
    }
    if (c2.leds(1) == 1) {
        msgerr(m, io, 3, "No bottom levels read");
    }
    if (c1.iubotr == 1 && c3.ibot == 0) {
        msgerr(m, io, 1, "Bottom friction not on, UBOT not computed");
    }

    if (c2.leds(2) == 2) {
        if (c2.leds(3) != 2) {
            msgerr(m, io, 3, "VY not read, while VX is read");
        }
        const float albc = -c2.alpg(2);
        c2.cosvc = math::cos(albc);
        c2.sinvc = math::sin(albc);
    }

    if (c2.leds(4) == 2) {
        c2.varfr = true;
    }

    if (c2.varfr && c3.ibot == 5) {
        msgerr(m, io, 1, "Ripples model active, space varying friction ignored");
        c2.varfr = false;
    }

    if (c2.leds(5) == 2) {
        if (c2.leds(6) != 2) {
            msgerr(m, io, 3, "WY not read, while WX is read");
        }
        c2.varwi = true;
        const float albc = -c2.alpg(5);
        c2.coswc = math::cos(albc);
        c2.sinwc = math::sin(albc);
    }

    if (c2.leds(7) == 2) {
        c2.varwlv = true;
    }

    if (c2.ifldyn(1) == 1 || c2.ifldyn(7) == 1) {
        c2.dyndep = true;
    }

    if (c2.optg == 5) {
        c3.bndchk = false;
    }

    // check number of sweeps meant for unstructured grid
    if (gd.nsweep == -999) {
        gd.nsweep = 3;
        // further optimization in case of no refraction/source terms
        if (c3.irefr == 0) {
            gd.nsweep = 4;
        }
        if (c3.iquad == 0 && c3.iwcap == 0 && c3.isurf == 0) {
            gd.nsweep = 4;
        }
        if (c3.offsrc) {
            gd.nsweep = 4;
        }
        if (c3.igen == 4 || c3.iqcm != 0) {
            gd.nsweep = 3;
        }
    }
    // nsweep = 1 cannot work naturally in case of SECTOR
    if (gd.nsweep == 1 && !c3.fulcir) {
        gd.nsweep = 3;
    }

    // adapt units in case of true energy
    if (c1.inrhog == 1) {
        for (const int ivtype : kIunt) {
            c1.ovunit(ivtype) = "W/m2";
        }
        c1.ovunit(19) = "W/m";
        c1.ovunit(21) = "Js/m2";
        c1.ovunit(22) = "J/m2";
        c1.ovunit(29) = "J/m2";
    }

    // check wind drag
    if (c3.iwind == 8) {
        // apply Hwang if wrong wind drag
        if (c3.idrag < 4) {
            c3.idrag = 4;
        }
    } else {
        // apply parabolic fit if wrong wind drag
        if (c3.idrag > 3) {
            c3.idrag = 2;
        }
    }
    if (c3.ibot == 5) {
        c3.idrag = 1;
    }

    // initialize reduction factor for wind input term
    c3.rdfsin.fill(0.F);

    // check negative wind input, if appropriate
    if (c3.zieger) {
        if (c3.rdcoef < 0.F || c3.rdcoef > 1.F) {
            msgerr(m, io, 2, "NEGATINP convention: it should be a positive fraction");
        }
    } else if (c3.rogers) {
        if (c3.rdcoef != 0.F) {
            msgerr(m, io, 1, "NEGATINP and ROGERS are incompatible ");
            c3.rdcoef = 0.F;
        }
    } else if (c3.ardhuin) {
        if (c3.rdcoef != 0.F) {
            msgerr(m, io, 1, "NEGATINP and ARDHUIN are incompatible ");
            c3.rdcoef = 0.F;
        }
    }

    if (c3.iwcap == 8) {
        c3.jpswel = 12;
    }

    // prepare QC model
    if (c3.iqcm != 0) {
        if (c3.iqcm == 1) {
            c3.irefr = 0;
        }
        c3.itfre = 0;
        c3.brescl = false;
        c3.bndchk = false;
    }

    // close input files containing stationary input fields
    for (int ifld = 1; ifld <= model::Swcomm2::numgrd; ++ifld) {
        if (c2.ifldyn(ifld) == 0 && c2.iflnds(ifld) != 0) {
            io.close(c2.iflnds(ifld));
            c2.iflnds(ifld) = 0;
        }
    }

    // computation of tail factors for moments of action spectrum
    for (int ip = 0; ip <= 3; ++ip) {
        const float pptail = c3.pwtail(1) - static_cast<float>(ip);
        c3.pwtail(5 + ip) = 1.F / (pptail * (1.F + (pptail * (c3.frinth - 1.F))));
    }

    // check location of output areas
    sprcon(m, io, xcgrid_, ycgrid_, kgrpnt_, kgrbnd_);

    // *** find obstacles crossing the points in the stencil  ***
    // *** in structured grids                                ***
    if (c3.numobs > 0 && c2.optg != 5 && !m.m_obsta.obstdone) {
        for (int indx = 1; indx <= c3.mcgrd; ++indx) {
            cross(1, indx) = 0;
            cross(2, indx) = 0;
        }

        const int itmp1 = c3.mxc;
        const int itmp2 = c3.myc;
        const int itmp3 = c3.mcgrd;
        c3.mxc = p.mxcgl;
        c3.myc = p.mycgl;
        c3.mcgrd = p.mcgrdgl;
        fortran::Array<int, 2> crossgl;
        crossgl.allocate({2, p.mcgrdgl});
        crossgl.fill(0);
        swobst(m, io, p.xgrdgl.data(), p.ygrdgl.data(), p.kgrpgl.data(), crossgl.data());
        c3.mxc = itmp1;
        c3.myc = itmp2;
        c3.mcgrd = itmp3;

        int ii = 1;
        for (int ix = p.mxf; ix <= p.mxl; ++ix) {
            for (int iy = p.myf; iy <= p.myl; ++iy) {
                const int indx = p.kgrpgl(ix, iy);
                if (indx != 1) {
                    ii = ii + 1;
                    cross(1, ii) = crossgl(1, indx);
                    cross(2, ii) = crossgl(2, indx);
                }
            }
        }
        crossgl.deallocate();
        m.m_obsta.obstdone = true;

        if (itest >= 120) {
            io.write(m.ocpcomm4.printf,
                     "('Links with obstacles crossing',/,"
                     "'     COMP COORD           LINK         VALUE')");
            for (int iiyy = 2; iiyy <= c3.myc; ++iiyy) {
                for (int iixx = 2; iixx <= c3.mxc; ++iixx) {
                    const int i1 = kgrpnt(iixx, iiyy);
                    for (int i2 = 1; i2 <= 2; ++i2) {
                        if (cross(i2, i1) != 0) {
                            io.write(m.ocpcomm4.printf,
                                     "(' POINT(',I4,',',I4,')','  CROSS(',I3,',',I5,')  = ',I5)")
                                << iixx << iiyy << i2 << i1 << cross(i2, i1);
                        }
                    }
                }
            }
        }
    }

    // check freeboard dependent transmission/reflection
    if (c3.numobs > 0) {
        for (std::size_t n = 0; n < walked(fobstac.size(), c3.numobs); ++n) {
            model::Obstdat& cobst = fobstac[n];
            int ifree = cobst.fbtyp1;
            const int itras = cobst.trtype;
            const int irfrd = cobst.rftyp3;
            if (ifree == 1 && (itras != 0 || irfrd == 1)) {
                msgerr(m, io, 1, "freeboard dependent factors cannot be");
                msgerr(m, io, 1, "applied to nonconstant transmission or");
                msgerr(m, io, 1, "reflection coefficients");
                ifree = 0;
            }
            cobst.fbtyp1 = ifree;
        }
    }

    // check radiating FIG energy and
    // determine frequency distribution to FIG source
    // (see Ardhuin et al., 2014)
    if (c3.numobs > 0) {
        for (std::size_t n = 0; n < walked(fobstac.size(), c3.numobs); ++n) {
            model::Obstdat& cobst = fobstac[n];
            const int ifig = cobst.igtyp;
            int itra = cobst.trtype;
            float trcf = cobst.trcoef(1);
            int ifree = cobst.fbtyp1;
            if (ifig == 1 && (itra != 0 || trcf != 0.F || ifree != 0)) {
                fortran::Character<120> msgstr;
                fortran::write_internal(msgstr.span(), "(A)")
                    << "transmission not allowed in case of radiated FIG energy";
                msgerr(m, io, 1, msgstr.trimmed());
                itra = 0;
                trcf = 0.F;
                ifree = 0;
            }
            cobst.trtype = itra;
            cobst.trcoef(1) = trcf;
            cobst.fbtyp1 = ifree;
            if (ifig == 1) {
                const float mfr = cobst.igcoef(6);
                const float shp = cobst.igcoef(7);
                cobst.igfrqd.allocate({c3.msc});
                cobst.igfrqd.fill(0.F);
                float fdn = 0.F;
                for (int jj = 1; jj <= c3.msc; ++jj) {
                    // swanmain.f:4085: minss, 1. the source.
                    const float figf =
                        math::pow(fortran::minss(((2.F * c3.pi) * mfr) / spcsig(jj), 1.F), shp);
                    cobst.igfrqd(jj) = figf;
                    fdn = fdn + (spcsig(jj) * figf);
                }
                for (int jj = 1; jj <= c3.msc; ++jj) {
                    cobst.igfrqd(jj) = (cobst.igfrqd(jj) / fdn) / c3.frintf;
                }
            }
        }
    }

    // skip below if no boundary conditions have been specified
    if (m.m_bndspec.alobnd) {
        float atmp = -999.F;
        int j = 0;

        for (const model::Bsdat& currbs : m.m_bndspec.fbs) {
            const int nbs = currbs.nbs;
            if (nbs == -999) {
                break;
            }
            for (int k = 1; k <= 4; ++k) {
                c3.spparm(k) = currbs.spparm(k);
            }
            j = j + 1;
            if (j == 1) {
                atmp = 0.F;
            }
            atmp = atmp + c3.spparm(3);
            c3.fshape = currbs.fshape;
            c3.dshape = currbs.dshape;
            sshape(m, io, bspecs.at(1, 1, nbs, 1), spcsig_, spcdir_, c3.fshape, c3.dshape);
        }

        if (j > 0) {
            atmp = atmp / static_cast<float>(j);
        }

        if (atmp != -999.F) {
            atmp = degcnv(m, io, atmp);
            altmp = atmp / 360.F;
            atmp = c3.pi2 * (altmp - static_cast<float>(fortran::nint(altmp)));
        }

        // set sweep direction based on either incoming wave direction
        // or wind direction, if user-given direction not specified
        if (!(gd.asort != -999.F)) {
            if (c3.nstatm == 0 || c2.nbfils == 0) {
                if (atmp != -999.F || c3.iwind == 0 || c2.varwi) {
                    gd.asort = atmp;
                } else {
                    gd.asort = c3.wdip;
                }
            }
        }

        std::fill_n(bgridp_, bgridp.size(), 0);
        const auto set_bgridp = [&](int indx, const model::Bgpdat& curbgp) {
            c2.nbgrpt = c2.nbgrpt + 1;
            const int nb = c2.nbgrpt;
            bgridp((6 * nb) - 5) = indx;
            for (int k = 2; k <= 6; ++k) {
                bgridp((6 * nb) - 6 + k) = curbgp.bgp(k);
            }
        };
        if (c2.optg != 5) {
            if (p.nbggl == 0) {
                p.nbggl = c2.nbgrpt;
            }
            c2.nbgrpt = 0;
            for (int ix = p.mxf; ix <= p.mxl; ++ix) {
                for (int iy = p.myf; iy <= p.myl; ++iy) {
                    const int indx = p.kgrpgl(ix, iy);
                    for (std::size_t n = 0; n < walked(fbgp.size(), p.nbggl); ++n) {
                        const model::Bgpdat& curbgp = fbgp[n];
                        const int indxgr = curbgp.bgp(1);
                        if (indxgr == indx) {
                            set_bgridp(kgrpnt(ix - p.mxf + 1, iy - p.myf + 1), curbgp);
                        }
                    }
                }
            }
        } else {
            const fortran::Array<int, 2>& bvertg = m.swancompdata.bvertg;
            if (p.nbggl == 0) {
                p.nbggl = c2.nbgrpt;
            }
            c2.nbgrpt = 0;
            for (std::size_t n = 0; n < walked(fbgp.size(), p.nbggl); ++n) {
                const model::Bgpdat& curbgp = fbgp[n];
                const int indxgr = curbgp.bgp(1);
                // ITMP = MINLOC(ABS(bvertg(:,2)-INDXGR)): the position of the
                // first minimum, counting from 1.
                int k = 0;
                int dmin = 0;
                for (fortran::Index i = bvertg.lbound(0); i <= bvertg.ubound(0); ++i) {
                    const int d = std::abs(bvertg(i, 2) - indxgr);
                    if (k == 0 || d < dmin) {
                        dmin = d;
                        k = static_cast<int>(i - bvertg.lbound(0)) + 1;
                    }
                }
                if (bvertg(k, 2) == indxgr) {
                    const int ix = bvertg(k, 1);
                    set_bgridp(ix, curbgp);
                }
            }
        }

        // --- test BGRIDP for unstructured mesh
        if (c2.optg == 5 && itest >= 50) {
            if (c2.nbgrpt > 0) {
                io.write(prtest, "*")
                    << " number of described boundary points in present subdomain " << c2.nbgrpt;
                for (int ib = 1; ib <= c2.nbgrpt; ++ib) {
                    const int ic = bgridp((6 * ib) - 5);
                    const int icg = p.parll ? gd.ivertg(ic) : ic;
                    if (bgridp((6 * ib) - 4) == 1) {
                        io.write(prtest, "(A,I7,2F18.9,I7)")
                            << " BGRIDP: INDXGL, XP, YP, bound marker " << icg
                            << (gd.xcugrd(ic) + c2.xoffs) << (gd.ycugrd(ic) + c2.yoffs)
                            << gd.vmark(ic);
                    }
                }
            }
        }
    }

    // --- allocate arrays for diffraction and set prop scheme to BSBT
    if (c3.idiffr == 1) {
        if (!df.difparam.allocated()) {
            df.difparam.allocate({c3.mcgrd});
        }
        if (!df.difpardx.allocated()) {
            df.difpardx.allocate({c3.mcgrd});
        }
        if (!df.difpardy.allocated()) {
            df.difpardy.allocate({c3.mcgrd});
        }
        m.swcomm4.propsn = 1;
        m.swcomm4.propss = 1;
    } else {
        if (!df.difparam.allocated()) {
            df.difparam.allocate({0});
        }
        if (!df.difpardx.allocated()) {
            df.difpardx.allocate({0});
        }
        if (!df.difpardy.allocated()) {
            df.difpardy.allocate({0});
        }
    }

    // --- check surfbeat
    if (c3.lsrfb) {
        const int ntf = m.swaniem.ntf;
        // check problem dimension
        if (c3.oned) {
            msgerr(m, io, 3, "surfbeat computation not allowed in 1D mode");
        }
        // check stationarity
        if (c3.nstatc != 0 || c3.nstatm != 0) {
            msgerr(m, io, 3, "surfbeat computation not allowed in non-stationary mode");
        } else {
            fortran::Character<120> msgstr;
            if (c3.ncompt == 1 && ntf < 0) {
                fortran::write_internal(msgstr.span(), "(A)")
                    << "current COMPUTE consists of computation of sea-swell spectrum followed "
                       "by bound ig waves";
                msgerr(m, io, 0, msgstr.trimmed());
            } else if (c3.ncompt == 2 && ntf > 0) {
                fortran::write_internal(msgstr.span(), "(A)")
                    << "current COMPUTE consists of computation of reflected (free) ig waves";
                msgerr(m, io, 0, msgstr.trimmed());
            } else if (c3.ncompt > 2) {
                fortran::write_internal(msgstr.span(), "(A)")
                    << "command COMPUTE must appear no more than twice in one simulation";
                msgerr(m, io, 3, msgstr.trimmed());
            }
        }
        // check grid and orientation
        if (c2.optg != 1) {
            msgerr(m, io, 3, "surfbeat only supported for rectilinear grids");
        } else {
            if (c3.alpc != 0.F) {
                fortran::Character<120> msgstr;
                fortran::write_internal(msgstr.span(), "(A)")
                    << "grid orientation is restricted to [alpc] = 0 in case of surfbeat";
                msgerr(m, io, 3, msgstr.trimmed());
            }
        }
        // check FIG energy
        if (c3.numobs > 0) {
            for (std::size_t n = 0; n < walked(fobstac.size(), c3.numobs); ++n) {
                model::Obstdat& cobst = fobstac[n];
                int ifig = cobst.igtyp;
                if (ifig == 1) {
                    msgerr(m, io, 2, "radiated FIG energy not allowed in case surfbeat");
                    ifig = 0;
                }
                cobst.igtyp = ifig;
            }
        }
        // check west boundary during first COMPUTE
        if (ntf < 0) {
            if (c2.nbgrpt != c3.myc) {
                msgerr(m, io, 3, "boundary specification is not correct in case of surfbeat");
                msgerr(m, io, 0, "please only west boundary should be specified");
            } else {
                int j = 0;
                for (int ii = 1; ii <= c2.nbgrpt; ++ii) {
                    const int indxgr = bgridp((6 * ii) - 5);
                    const int indx = kgrpnt(1, ii);  // ix=1: west
                    if (bgridp((6 * ii) - 4) == 1) {
                        if (indxgr != indx) {
                            j = j + 1;
                        }
                    }
                }
                if (j != 0) {
                    msgerr(m, io, 3, "location of boundary must be west in case of surfbeat");
                }
            }
        }
    }

    // --- preparation for triads
    if (c3.itriad > 0) {
        // SWAN leaves ISTAT undefined when ITRIAD is none of these.
        int istat = 0;
        // *** allocate frequency- and space-dependent data for triads
        if (c3.itriad == 1 || c3.itriad == 11) {
            s3.msc4d = c3.msc;
            istat = 0;
            if (!s3.qtri2.allocated()) {
                istat = allocate_stat(s3.qtri2, {c3.msc, c3.mcgrd, 2});
            }
            if (!s3.qtri1.allocated()) {
                s3.qtri1.allocate({0, 0});
            }
        } else if (c3.itriad == 2 || c3.itriad == 3) {
            s3.msc4d = (c3.msc * c3.msc) + ((c3.msc * (c3.msc - 1)) / 2);
            if (!s3.qtri1.allocated()) {
                s3.qtri1.allocate({s3.msc4d, 2});
            }
            istat = 0;
            if (!s3.qtri2.allocated()) {
                istat = allocate_stat(s3.qtri2, {s3.msc4d, c3.mcgrd, 4});
            }
        } else if (c3.itriad == 5) {
            if (s3.tcoll) {
                s3.msc4d = (c3.msc * (c3.msc - 1)) / 2;
            } else {
                s3.msc4d = c3.msc * c3.msc;
            }
            if (!s3.qtri1.allocated()) {
                s3.qtri1.allocate({s3.msc4d, 2});
            }
            istat = 0;
            if (!s3.qtri2.allocated()) {
                istat = allocate_stat(s3.qtri2, {s3.msc4d, c3.mcgrd, 2});
            }
        }
        if (istat != 0) {
            const fortran::Character<20> chars = numstr(istat, model::Ocpcomm4::rnan, "(I6)");
            int if1 = 0;
            int il1 = 0;
            txpbla(chars.view(), if1, il1);
            const fortran::Character<120> msgstr(
                "Allocation problem: array QTRI and return code is " +
                std::string(chars.substr(if1, il1)));
            msgerr(m, io, 4, msgstr.view());
            return;
        }
    } else {
        if (!s3.qtri1.allocated()) {
            s3.qtri1.allocate({0, 0});
        }
        if (!s3.qtri2.allocated()) {
            s3.qtri2.allocate({0, 0, 0});
        }
    }

    if (c3.ibiph == 3) {
        if (!s3.bphtmp.allocated()) {
            s3.bphtmp.allocate({c3.mcgrd});
        }
        s3.bphtmp.fill(0.F);
    }

    // reset full directional integration parameter for CCA approach
    if (c3.ptriad(8) != -1.F) {
        const float pwdth = (c3.ptriad(8) * c3.pi) / 180.F;
        int mth = c3.mdc;
        if (!c3.fulcir) {
            mth = c3.mdc - 1;
        }
        if (!(pwdth < static_cast<float>(mth) * c3.ddir)) {
            c3.ptriad(8) = -1.F;
        }
    }

    // check biphase in case no triads
    if (c3.itriad == 0) {
        if (c3.isurf == 7) {
            c3.ibiph = 2;
            c3.ptriad(9) = 1.F;
        }
    }
}

}  // namespace barracuda::swan
