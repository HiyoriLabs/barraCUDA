// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "boundary/snexti.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include "boundary/rbfile.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/svalqi.hpp"
#include "input/flfile.hpp"
#include "mathlib/math.hpp"
#include "service/sintrp.hpp"
#include "service/swbroadc.hpp"

namespace barracuda::swan {

void snexti(model::Modules& m, fortran::Io& io, float* bspecs_, const int* bgridp_, float* compda_,
            float* ac1_, float* ac2_, const float* spcsig_, const float* spcdir_,
            const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_, const int* xytst_,
            const float* depth_, float* wlevl_, float* fric_, float* uxb_, float* uyb_,
            float* nplaf_, float* turbf_, float* mudlf_, float* wxi_, float* aicef_, float* hicef_,
            float* hssf_, float* tssf_, float* dssf_, float* wyi_) {
    static int ient = 0;
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    const model::Swcomm2& c2 = m.swcomm2;
    const model::Swcomm3& c3 = m.swcomm3;
    const model::MParall& par = m.m_parall;
    const model::SwanGriddata& gd = m.swangriddata;
    if (c4.ltrace) {
        strace(m, io, ient, "SNEXTI");
    }
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int nptst = m.swcomm4.nptst;
    const fortran::ArrayView<const int, 1> bgridp(bgridp_,
                                                  {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const int, 1> xytst(xytst_,
                                                 {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<float, 3> ac1(ac1_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 4> bspecs(bspecs_, {mdc, msc, c2.nbspec, 2});
    const fortran::ArrayView<float, 2> compda(compda_, {mcgrd, c3.mcmvar});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> depth(depth_,
                                                   {fortran::Bounds(1, fortran::kAssumedSize)});
    fortran::Fixed<float, 10> tstval;
    // SNEXTI counts its test points with SWCOMM4's IPTST, which keeps the
    // count past the last.
    int& iptst = m.swcomm4.iptst;
    int ierr = 0;
    // (/0./), the second field of a scalar quantity.
    std::array<float, 1> none = {0.F};

    // The values of COMPDA column jcol in the first ten test points, after
    // title for the first.
    const auto test_points = [&](std::string_view label, int jcol) {
        const int last = std::min(10, nptst);
        for (iptst = 1; iptst <= last; ++iptst) {
            if (c2.optg != 5) {
                const int ixp = xytst((2 * iptst) - 1);
                const int iyp = xytst(2 * iptst);
                tstval(iptst) = compda(kgrpnt(ixp, iyp), jcol);
            } else {
                const int ivp = xytst(iptst);
                tstval(iptst) = compda(ivp, jcol);
            }
        }
        fortran::Transfer write = io.write(c4.prtest, "(A, 10(1X,E11.4))");
        write << label;
        for (iptst = 1; iptst <= last; ++iptst) {
            write << tstval(iptst);
        }
    };
    // A scalar field that varies in time: igr is its input grid, arr its
    // array, and jcol1 to jcol3 its COMPDA columns.
    const auto scalar_field = [&](int igr, float* arr, int jcol1, int jcol2, int jcol3,
                                  std::string_view title, std::string_view label) {
        if (c2.ifldyn(igr) != 1) {
            return true;
        }
        flfile(m, io, igr, 0, arr, none.data(), jcol1, jcol2, jcol3, 0, 0, 0, 1.F, 0.F, compda_,
               xcgrid_, ycgrid_, kgrpnt_, ierr);
        if (stpnow(m, io)) {
            return false;
        }
        if (nptst > 0) {
            io.write(c4.prtest, "(A)") << title;
            test_points(label, jcol3);
        }
        return true;
    };

    if (c3.nstatc == 1) {
        if (c3.itermx > 1 || m.swcomm4.propsc == 3) {
            for (int ixy = 1; ixy <= mcgrd; ++ixy) {
                for (int iss = 1; iss <= msc; ++iss) {
                    for (int idd = 1; idd <= mdc; ++idd) {
                        ac1(idd, iss, ixy) = ac2(idd, iss, ixy);
                    }
                }
            }
        }
    }

    if (par.inode == model::MParall::master) {
        if (c4.itest >= 80) {
            io.write(c4.prtest, "*") << " number of boundary files " << c2.nbfils;
        }
        std::vector<model::Bspcdat>& files = m.m_bndspec.fbndfil;
        for (int ibfile = 1; ibfile <= c2.nbfils; ++ibfile) {
            model::Bspcdat& curbfl = files[static_cast<std::size_t>(ibfile - 1)];
            rbfile(m, io, spcsig_, spcdir_, curbfl.bfiled.data(), curbfl.bsploc.data(),
                   curbfl.bspdir.data(), curbfl.bspfrq.data(), bspecs_, xytst_);
            if (stpnow(m, io)) {
                return;
            }
            if (static_cast<std::size_t>(ibfile) >= files.size()) {
                break;
            }
        }
    }
    swbroadc(m, io, bspecs_, ((2 * mdc) * msc) * c2.nbspec, par.swreal);
    if (stpnow(m, io)) {
        return;
    }

    if (c2.nbgrpt > 0) {
        if (c4.itest >= 80) {
            io.write(c4.prtest, "*") << " number of boundary points " << c2.nbgrpt;
        }
        for (int ibgrid = 1; ibgrid <= c2.nbgrpt; ++ibgrid) {
            const int indxgr = bgridp((6 * ibgrid) - 5);
            if (bgridp((6 * ibgrid) - 4) != 1) {
                continue;
            }
            const float w1 = 0.001F * static_cast<float>(bgridp((6 * ibgrid) - 3));
            const int k1 = bgridp((6 * ibgrid) - 2);
            const float w2 = 1.F - w1;
            const int k2 = bgridp(6 * ibgrid);
            sintrp(m, io, w1, w2, bspecs.at(1, 1, k1, 1), bspecs.at(1, 1, k2, 1),
                   ac2.at(1, 1, indxgr), spcdir_, spcsig_);
            float etot = 0.F;
            for (int is = 1; is <= msc; ++is) {
                const float sig2 = spcsig(is) * spcsig(is);
                for (int id = 1; id <= mdc; ++id) {
                    etot = etot + (sig2 * ac2(id, is, indxgr));
                }
            }
            float hs = 0.F;
            if (etot > 0.F) {
                hs = 4.F * math::sqrt((c3.frintf * c3.ddir) * etot);
            } else {
                hs = 0.F;
            }
            compda(indxgr, c3.jhsibc) = hs;
            if (nptst <= 0) {
                continue;
            }
            for (iptst = 1; iptst <= nptst; ++iptst) {
                int ixp = 0;
                int iyp = 0;
                int ivp = 0;
                bool lpb = false;
                if (c2.optg != 5) {
                    ixp = xytst((2 * iptst) - 1);
                    iyp = xytst(2 * iptst);
                    lpb = indxgr == kgrpnt(ixp, iyp);
                } else {
                    ivp = xytst(iptst);
                    lpb = indxgr == ivp;
                }
                if (!lpb) {
                    continue;
                }
                if (c2.optg != 5) {
                    io.write(c4.prtest, "(' boundary point', 3I8, 2(F8.3, I4))")
                        << ibgrid << ixp - 1 << iyp - 1 << w1 << k1 << w2 << k2;
                } else {
                    io.write(c4.prtest, "(' boundary vertex', 2I8, 2(F8.3, I4))")
                        << ibgrid << ivp << w1 << k1 << w2 << k2;
                }
                float ax = 0.F;
                float ay = 0.F;
                float atot = 0.F;
                float astot = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    float aadd = 0.F;
                    float asadd = 0.F;
                    for (int is = 1; is <= msc; ++is) {
                        const float sig = spcsig(is);
                        const float aa = sig * ac2(id, is, indxgr);
                        aadd = aadd + aa;
                        asadd = asadd + (sig * aa);
                    }
                    ax = ax + (aadd * spcdir(id, 2));
                    ay = ay + (aadd * spcdir(id, 3));
                    atot = atot + aadd;
                    astot = astot + asadd;
                }
                float aper = 0.F;
                float adeg = 0.F;
                if (astot > 0.F) {
                    hs = 4.F * math::sqrt((c3.frintf * c3.ddir) * astot);
                    aper = (c3.pi2 * atot) / astot;
                    adeg = (180.F / c3.pi) * math::atan2(ay, ax);
                } else {
                    hs = 0.F;
                    aper = -999.F;
                    adeg = -999.F;
                }
                io.write(c4.prtest, "(' Hs, Per, Dir: ', 3E12.4)") << hs << aper << adeg;
            }
        }
    }

    // --- update input fields (wind, water level etc.)
    // fields 5 and 6: wind
    if (c2.ifldyn(5) == 1) {
        flfile(m, io, 5, 6, wxi_, wyi_, 0, c3.jwx2, c3.jwx3, 0, c3.jwy2, c3.jwy3, c2.coswc,
               c2.sinwc, compda_, xcgrid_, ycgrid_, kgrpnt_, ierr);
        if (stpnow(m, io)) {
            return;
        }
        if (nptst > 0) {
            io.write(c4.prtest, "(A)") << " wind from file in test points";
            test_points(" X-comp: ", c3.jwx3);
            test_points(" Y-comp: ", c3.jwy3);
        }
    }
    // field 4: friction coefficient
    if (!scalar_field(4, fric_, 0, c3.jfrc2, c3.jfrc3, " fric coeff from file in test points",
                      "friction: ")) {
        return;
    }
    // field 7: water level
    if (c2.ifldyn(7) == 1) {
        flfile(m, io, 7, 0, wlevl_, none.data(), c3.jwlv1, c3.jwlv2, c3.jwlv3, 0, 0, 0, 1.F, 0.F,
               compda_, xcgrid_, ycgrid_, kgrpnt_, ierr);
        if (stpnow(m, io)) {
            return;
        }
        // the depth follows the water level
        const auto new_depth = [&](int indx, float dep) {
            compda(indx, c3.jdp1) = compda(indx, c3.jdp2);
            const float wlvl = compda(indx, c3.jwlv2);
            const float depw = (dep + wlvl) + c3.wlev;
            compda(indx, c3.jdp2) = depw;
            if (c3.lsetup > 0) {
                compda(indx, c3.jdpsav) = compda(indx, c3.jdp2);
            }
        };
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            for (int iy = 1; iy <= c3.myc; ++iy) {
                const int indx = kgrpnt(ix, iy);
                if (indx > 1) {
                    const float xp = xcgrid(ix, iy);
                    const float yp = ycgrid(ix, iy);
                    new_depth(indx, svalqi(m, io, xp, yp, 1, depth_, 1, ix, iy));
                }
            }
        }
        for (int indx = 1; indx <= gd.nverts; ++indx) {
            const float xp = gd.xcugrd(indx);
            const float yp = gd.ycugrd(indx);
            int jvert = 0;
            if (!par.parll) {
                jvert = indx;
            } else {
                jvert = gd.ivertg(indx);
            }
            float dep = 0.F;
            if (c2.igtype(1) == 3) {
                dep = depth(jvert);
            } else {
                dep = svalqi(m, io, xp, yp, 1, depth_, 1, 0, 0);
            }
            new_depth(indx, dep);
        }
        if (nptst > 0) {
            io.write(c4.prtest, "(A)") << " water level from file in test points";
            test_points(" W-level: ", c3.jwlv3);
        }
    }
    // fields 2 and 3: current velocity
    if (c2.ifldyn(2) == 1) {
        flfile(m, io, 2, 3, uxb_, uyb_, c3.jvx1, c3.jvx2, c3.jvx3, c3.jvy1, c3.jvy2, c3.jvy3,
               c2.cosvc, c2.sinvc, compda_, xcgrid_, ycgrid_, kgrpnt_, ierr);
        if (stpnow(m, io)) {
            return;
        }
        // the current is limited to a fraction of the wave speed in
        // shallow water; whether it was, is reported in ERRPTS
        const auto limit = [&](int indx) {
            const float depw = compda(indx, c3.jdp2);
            if (depw <= 0.F) {
                return false;
            }
            const float uu = compda(indx, c3.jvx2);
            const float vv = compda(indx, c3.jvy2);
            const float vtot = math::sqrt((uu * uu) + (vv * vv));
            const float cgmax = c3.pnums(18) * math::sqrt(c3.grav * depw);
            if (vtot > cgmax) {
                const float cgfact = cgmax / vtot;
                compda(indx, c3.jvx2) = uu * cgfact;
                compda(indx, c3.jvy2) = vv * cgfact;
                return true;
            }
            return false;
        };
        const int errpts = m.swcomm1.errpts;
        for (int ix = 1; ix <= c3.mxc; ++ix) {
            for (int iy = 1; iy <= c3.myc; ++iy) {
                const int indx = kgrpnt(ix, iy);
                if (indx > 1 && limit(indx) && errpts > 0 && par.iammaster) {
                    io.write(errpts, "(I4, 1X, I4, 1X, I2)")
                        << (ix + par.mxf) - 1 << (iy + par.myf) - 1 << 1;
                }
            }
        }
        for (int indx = 1; indx <= gd.nverts; ++indx) {
            if (limit(indx) && errpts > 0) {
                io.write(errpts, "(I4, 1X, I2)") << indx << 1;
            }
        }
        if (nptst > 0) {
            io.write(c4.prtest, "(A)") << " current vel from file in test points";
            test_points(" X-comp: ", c3.jvx3);
            test_points(" Y-comp: ", c3.jvy3);
        }
    }
    // fields 11 to 18: vegetation, turbulent viscosity, mud, ice and the
    // sea-swell fields
    struct Field {
        int igr;
        float* arr;
        int jcol1;
        int jcol2;
        int jcol3;
        std::string_view title;
        std::string_view label;
    };
    const std::array<Field, 8> fields = {{
        {11, nplaf_, 0, c3.jnpla2, c3.jnpla3, " # plants/m2 from file in test points",
         " veg dens: "},
        {12, turbf_, 0, c3.jturb2, c3.jturb3, " turb visc from file in test points",
         " turb visc: "},
        {13, mudlf_, c3.jmudl1, c3.jmudl2, c3.jmudl3, " mud layer from file in test points",
         " mud layer: "},
        {14, aicef_, 0, c3.jaice2, c3.jaice3, " ice frac. from file in test points",
         " ice frac.: "},
        {15, hicef_, 0, c3.jhice2, c3.jhice3, " ice thick. from file in test points",
         " ice thick.: "},
        {16, hssf_, 0, c3.jhss2, c3.jhss3, " sea-swell Hs from file in test points",
         " sea-swell Hs: "},
        {17, tssf_, 0, c3.jtss2, c3.jtss3, " sea-swell Tm from file in test points",
         " sea-swell Tm: "},
        {18, dssf_, 0, c3.jdss2, c3.jdss3, " sea-swell Dir from file in test points",
         " sea-swell Dir: "},
    }};
    for (const Field& f : fields) {
        if (!scalar_field(f.igr, f.arr, f.jcol1, f.jcol2, f.jcol3, f.title, f.label)) {
            return;
        }
    }
}

}  // namespace barracuda::swan
