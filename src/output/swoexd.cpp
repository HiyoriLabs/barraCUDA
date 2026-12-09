// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoexd.hpp"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "grid/swanfindpoint.hpp"
#include "mathlib/math.hpp"
#include "output/swaninterpolateoutput.hpp"
#include "output/swipol.hpp"

namespace barracuda::swan {
namespace {

// MINVAL as gfortran computes it: NaNs are skipped, unless all are NaN.
float minval(std::span<const float> a) {
    float limit = std::numeric_limits<float>::infinity();
    bool found = false;
    for (const float x : a) {
        if (!found) {
            if (x <= limit) {
                limit = x;
                found = true;
            }
        } else if (x < limit) {
            limit = x;
        }
    }
    if (!found) {
        return a.empty() ? std::numeric_limits<float>::max()
                         : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

}  // namespace

void swoexd(model::Modules& m, fortran::Io& io, std::string_view rtype, const bool* oqproc_,
            int mip, const float* xc_, const float* yc_, const int* voqr_, float* voq_,
            const float* compda_, const int* kgrpnt_, const float* force_, const bool* cross_,
            int* ionod_, int irq) {
    static int ient = 0;
    strace(m, io, ient, "SWOEXD");
    const auto& c1 = m.swcomm1;
    const auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& od = m.outp_data;
    const auto& par = m.m_parall;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<const bool, 1> oqproc(oqproc_, {assumed});
    const fortran::ArrayView<const float, 1> xc(xc_, {assumed});
    const fortran::ArrayView<const float, 1> yc(yc_, {assumed});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<float, 2> voq(voq_, {mip, assumed});
    const fortran::ArrayView<const float, 2> compda(compda_, {c3.mcgrd, c3.mcmvar});
    const fortran::ArrayView<int, 1> ionod(ionod_, {assumed});

    // WRITE (PRTEST, 121) of the items, at ITEST 50 or IOUTES level.
    const auto test = [&](int level, std::initializer_list<int> items) {
        if (itest >= 50 || c4.ioutes >= level) {
            auto line = io.write(prtest, "(' SWOEXD, type:', 4I3)");
            for (const int item : items) {
                line << item;
            }
        }
    };
    // VOQ(1,col), also when MIP is 0 and VOQ holds no element.
    const auto column = [&](int col) {
        return voq_ + (static_cast<std::ptrdiff_t>(col - 1) * mip);
    };
    // KVERT, the vertex of each location, which SwanInterpolateOutput takes.
    std::vector<int> kvert;
    // finp, given at the grid points, interpolated into column col of VOQ,
    // with the exception value of quantity ivtype.
    const auto interpolate = [&](const float* finp, int ivtype, int col) {
        if (c2.optg != 5) {
            swipol(m, io, finp, c1.ovexcv(ivtype), xc_, yc_, mip, cross_, column(col), kgrpnt_,
                   &compda(1, c3.jdp2));
        } else {
            swaninterpolateoutput(m, io, column(col), column(1), column(2), finp, mip, kvert.data(),
                                  c1.ovexcv(ivtype));
        }
    };
    // As interpolate, with every grid point counting as wet: SWIPOL sees a
    // DEPMIN below the lowest depth.
    const auto interpolate_wet = [&](const float* finp, int ivtype, int col) {
        if (c2.optg != 5) {
            const float rtmp = c3.depmin;
            c3.depmin = -(
                10.F * std::abs(minval({&compda(1, c3.jdp2), static_cast<std::size_t>(c3.mcgrd)})));
            swipol(m, io, finp, c1.ovexcv(ivtype), xc_, yc_, mip, cross_, column(col), kgrpnt_,
                   &compda(1, c3.jdp2));
            c3.depmin = rtmp;
        } else {
            // interpolation done in all active and non-active points
            auto& vert = m.swangridobjects.gridobject.vert_grid;
            const int nverts = m.swangriddata.nverts;
            const auto ltmp = std::make_unique<bool[]>(static_cast<std::size_t>(nverts));
            for (int i = 1; i <= nverts; ++i) {
                ltmp[static_cast<std::size_t>(i - 1)] = vert(i).active;
            }
            for (int i = 1; i <= nverts; ++i) {
                vert(i).active = true;
            }
            swaninterpolateoutput(m, io, column(col), column(1), column(2), finp, mip, kvert.data(),
                                  c1.ovexcv(ivtype));
            for (int i = 1; i <= nverts; ++i) {
                vert(i).active = ltmp[static_cast<std::size_t>(i - 1)];
            }
        }
    };
    const auto fill = [&](int col, float value) {
        for (int ip = 1; ip <= mip; ++ip) {
            voq(ip, col) = value;
        }
    };
    // Quantity ivtype from COMPDA column j where SWAN keeps one (j > 1),
    // otherwise its exception value.
    const auto kept = [&](int ivtype, int j) {
        if (j > 1) {
            interpolate(&compda(1, j), ivtype, voqr(ivtype));
        } else {
            fill(voqr(ivtype), c1.ovexcv(ivtype));
        }
    };
    // Quantity ivtype in W/m2 rather than m2/s, if INRHOG is 1.
    const auto times_rhog = [&](int ivtype) {
        if (c1.inrhog == 1) {
            for (int ip = 1; ip <= mip; ++ip) {
                const float f1 = voq(ip, voqr(ivtype));
                if (!eqreal(m, io, f1, c1.ovexcv(ivtype))) {
                    voq(ip, voqr(ivtype)) = f1 * c3.rho * c3.grav;
                }
            }
        }
    };
    // A vector's components in columns jvqx and jvqy turned from
    // computational to user directions.
    const auto rotate = [&](int jvqx, int jvqy) {
        for (int ip = 1; ip <= mip; ++ip) {
            const float uxloc = voq(ip, jvqx);
            const float uyloc = voq(ip, jvqy);
            voq(ip, jvqx) = c1.coscq * uxloc - c1.sincq * uyloc;
            voq(ip, jvqy) = c1.sincq * uxloc + c1.coscq * uyloc;
        }
    };

    if (itest >= 100 || c4.ioutes >= 10) {
        auto line = io.write(prtest, "(' Entry SWOEXD ', 11L2, I8)");
        for (int jj = 1; jj <= 10; ++jj) {
            line << oqproc(jj);
        }
        line << oqproc(26) << mip;
    }
    const int ivxp = 1;
    const int ivyp = 2;

    // distance
    if (oqproc(3)) {
        const int ivdist = voqr(3);
        float rdist = 0.F;
        for (int ip = 1; ip <= mip; ++ip) {
            if (ip == 1) {
                rdist = 0.F;
            } else {
                float rdx = voq(ip, ivxp) - voq(ip - 1, ivxp);
                float rdy = voq(ip, ivyp) - voq(ip - 1, ivyp);
                if (c4.kspher > 0) {
                    // spherical coordinates: distance is expressed in m
                    rdx = rdx * c4.lendeg *
                          math::cos(c3.degrad *
                                    (c2.yoffs + 0.5F * (voq(ip, ivyp) + voq(ip - 1, ivyp))));
                    rdy = rdy * c4.lendeg;
                }
                rdist = rdist + std::sqrt(rdx * rdx + rdy * rdy);
            }
            voq(ip, ivdist) = rdist;
        }
    }

    if (c2.optg == 5) {
        // find closest vertex for given point in case of unstructured grid
        kvert.resize(static_cast<std::size_t>(mip));
        if (!od.lcompgrd) {
            for (int ip = 1; ip <= mip; ++ip) {
                swanfindpoint(m, io, voq(ip, 1), voq(ip, 2),
                              kvert[static_cast<std::size_t>(ip - 1)]);
            }
        } else {
            std::iota(kvert.begin(), kvert.end(), 1);
        }
    }

    // depth
    if (oqproc(4)) {
        test(10, {4, voqr(4), c3.jdp2});
        interpolate(&compda(1, c3.jdp2), 4, voqr(4));
    }

    // current velocity
    if (oqproc(5)) {
        const int jvqx = voqr(5);
        const int jvqy = jvqx + 1;
        test(10, {5, voqr(5), c3.jvx2});
        if (c3.icur == 1) {
            interpolate(&compda(1, c3.jvx2), 5, jvqx);
            interpolate(&compda(1, c3.jvy2), 5, jvqy);
            rotate(jvqx, jvqy);
        } else {
            fill(jvqx, 0.F);
            fill(jvqy, 0.F);
        }
    }

    // orbital velocity near the bottom
    if (oqproc(6)) {
        test(20, {6, voqr(6)});
        interpolate(&compda(1, c3.jubot), 6, voqr(6));
        const int kk = voqr(6);
        const float rr = std::sqrt(2.F);
        for (int ip = 1; ip <= mip; ++ip) {
            const float ubloc = voq(ip, kk);
            if (!eqreal(m, io, ubloc, c1.ovexcv(6))) {
                voq(ip, kk) = rr * ubloc;
            }
        }
    }

    // root mean square orbital velocity near the bottom
    if (oqproc(34)) {
        test(10, {34, voqr(34)});
        interpolate(&compda(1, c3.jubot), 34, voqr(34));
    }

    // peak orbital velocity near the bottom
    if (oqproc(50)) {
        test(10, {50, voqr(50), c3.jpbot});
        kept(50, c3.jpbot);
    }

    // total dissipation
    if (oqproc(7)) {
        test(10, {7, voqr(7)});
        interpolate(&compda(1, c3.jdiss), 7, voqr(7));
        times_rhog(7);
    }

    // dissipations by bottom friction, surf breaking, whitecapping,
    // vegetation, turbulence, mud and sea ice
    for (const auto& [ivtype, j] :
         {std::pair{54, c3.jdsxb}, std::pair{55, c3.jdsxs}, std::pair{56, c3.jdsxw},
          std::pair{57, c3.jdsxv}, std::pair{72, c3.jdsxt}, std::pair{74, c3.jdsxm},
          std::pair{75, c3.jdsxl}}) {
        if (oqproc(ivtype)) {
            test(10, {ivtype, voqr(ivtype), j});
            kept(ivtype, j);
            times_rhog(ivtype);
        }
    }
    if (oqproc(76)) {
        test(10, {76, voqr(76), c3.jdsxi});
        kept(76, c3.jdsxi);
    }

    // sea ice concentration
    if (oqproc(77)) {
        test(10, {77, voqr(77), c3.jaice2});
        if (c2.varaice) {
            interpolate(&compda(1, c3.jaice2), 77, voqr(77));
        } else {
            const float f1 = c3.pice(1);
            for (int ip = 1; ip <= mip; ++ip) {
                if (!eqreal(m, io, f1, c1.ovexcv(77))) {
                    voq(ip, voqr(77)) = f1;
                }
            }
        }
    }

    // sea ice thickness
    if (oqproc(78)) {
        test(10, {78, voqr(78), c3.jhice2});
        if (c3.jhice2 > 1) {
            interpolate(&compda(1, c3.jhice2), 78, voqr(78));
        } else {
            fill(voqr(78), c3.pice(2));
        }
    }

    // generation, redistribution, propagation and radiation stress terms
    for (const auto& [ivtype, j] :
         {std::pair{60, c3.jgenr}, std::pair{61, c3.jgsxw}, std::pair{62, c3.jreds},
          std::pair{63, c3.jrsxq}, std::pair{64, c3.jrsxt}, std::pair{79, c3.jrsxb},
          std::pair{80, c3.jrsxc}, std::pair{65, c3.jtran}, std::pair{66, c3.jtsxg},
          std::pair{67, c3.jtsxt}, std::pair{68, c3.jtsxs}, std::pair{69, c3.jrads}}) {
        if (oqproc(ivtype)) {
            test(10, {ivtype, voqr(ivtype), j});
            kept(ivtype, j);
            times_rhog(ivtype);
        }
    }

    // number of plants per square meter, and turbulent viscosity
    for (const auto& [ivtype, j] : {std::pair{70, c3.jnpla2}, std::pair{73, c3.jturb2}}) {
        if (oqproc(ivtype)) {
            test(10, {ivtype, voqr(ivtype), j});
            kept(ivtype, j);
        }
    }

    // fraction of breaking waves
    if (oqproc(8)) {
        test(10, {8, voqr(8), c3.jqb});
        interpolate(&compda(1, c3.jqb), 8, voqr(8));
    }

    // breaker parameter
    if (oqproc(82)) {
        test(10, {82, voqr(82), c3.jgamma});
        if (c3.jgamma > 1) {
            interpolate(&compda(1, c3.jgamma), 82, voqr(82));
        } else {
            fill(voqr(82), c3.psurf(2));
        }
    }

    // wind velocity
    if (oqproc(26)) {
        const int jvqx = voqr(26);
        const int jvqy = jvqx + 1;
        test(10, {26, voqr(26), c3.jwx2});
        if (c2.varwi) {
            interpolate(&compda(1, c3.jwx2), 26, jvqx);
            interpolate(&compda(1, c3.jwy2), 26, jvqy);
            rotate(jvqx, jvqy);
        } else {
            const float uxloc = c3.u10 * math::cos(c3.wdip);
            const float uyloc = c3.u10 * math::sin(c3.wdip);
            for (int ip = 1; ip <= mip; ++ip) {
                voq(ip, jvqx) = c1.coscq * uxloc - c1.sincq * uyloc;
                voq(ip, jvqy) = c1.sincq * uxloc + c1.coscq * uyloc;
            }
        }
    }

    // difference in wave height between iterations
    if (oqproc(30)) {
        test(10, {30, voqr(30), c3.jdhs});
        interpolate(&compda(1, c3.jdhs), 30, voqr(30));
    }

    // difference in mean period between iterations
    if (oqproc(31)) {
        test(20, {31, voqr(31), c3.jdtm});
        interpolate(&compda(1, c3.jdtm), 31, voqr(31));
    }

    // energy leak over the boundaries of the spectral sector
    if (oqproc(9)) {
        test(20, {9, voqr(9), c3.jleak});
        interpolate(&compda(1, c3.jleak), 9, voqr(9));
        times_rhog(9);
    }

    // friction velocity, zero-elevation surface roughness, wave-induced
    // stress and drag coefficient
    for (const auto& [ivtype, j] : {std::pair{35, c3.justar}, std::pair{36, c3.jzel},
                                    std::pair{37, c3.jtauw}, std::pair{38, c3.jcdrag}}) {
        if (oqproc(ivtype)) {
            test(20, {ivtype, voqr(ivtype), j});
            kept(ivtype, j);
        }
    }

    // setup
    if (oqproc(39)) {
        test(10, {39, voqr(39), c3.jsetup});
        if (c3.lsetup > 0) {
            interpolate(&compda(1, c3.jsetup), 39, voqr(39));
        } else {
            fill(voqr(39), c1.ovexcv(39));
        }
    }

    // wave-induced force, on unstructured grids
    if (oqproc(20) && c2.optg == 5) {
        test(10, {20, voqr(20), 0});
        const fortran::ArrayView<const float, 2> force(force_, {m.swangriddata.nverts, 2});
        swaninterpolateoutput(m, io, column(voqr(20)), column(1), column(2), &force(1, 1), mip,
                              kvert.data(), c1.ovexcv(20));
        swaninterpolateoutput(m, io, column(voqr(20) + 1), column(1), column(2), &force(1, 2), mip,
                              kvert.data(), c1.ovexcv(20));
    }

    // root mean square of the surface elevation
    if (oqproc(45)) {
        test(10, {45, voqr(45), c3.jursel});
        interpolate(&compda(1, c3.jursel), 45, voqr(45));
    }

    // biphase, in degrees
    if (oqproc(83)) {
        test(10, {83, voqr(83), c3.jbiph});
        interpolate(&compda(1, c3.jbiph), 83, voqr(83));
        for (int ip = 1; ip <= mip; ++ip) {
            const float f1 = voq(ip, voqr(83));
            if (!eqreal(m, io, f1, c1.ovexcv(83))) {
                voq(ip, voqr(83)) = f1 * 180.F / c3.pi;
            }
        }
    }

    // air-sea temperature difference
    if (oqproc(46)) {
        test(10, {46, voqr(46), c3.jastd2});
        if (c2.varast) {
            interpolate(&compda(1, c3.jastd2), 46, voqr(46));
        } else {
            fill(voqr(46), c1.ovexcv(46));
        }
    }

    // diffraction parameter
    if (oqproc(49)) {
        if (c3.idiffr == 1) {
            test(10, {49, voqr(49), 0});
            interpolate(m.m_diffr.difparam.data(), 49, voqr(49));
        } else {
            fill(voqr(49), 1.F);
        }
    }

    // time
    if (oqproc(41)) {
        fill(voqr(41), static_cast<float>(m.timecomm.timco) - c1.outpar(1));
    }

    // friction coefficient
    if (oqproc(27)) {
        test(10, {27, voqr(27), c3.jfrc2});
        if (c2.varfr) {
            interpolate_wet(&compda(1, c3.jfrc2), 27, voqr(27));
        } else {
            float f1 = 0.F;
            if (c3.ibot == 1) {
                f1 = c3.pbot(3);
            }
            if (c3.ibot == 2) {
                f1 = c3.pbot(2);
            }
            if (c3.ibot == 3) {
                f1 = c3.pbot(5);
            }
            if (c3.ibot == 5) {
                f1 = c3.pbot(7);
            }
            for (int ip = 1; ip <= mip; ++ip) {
                if (!eqreal(m, io, f1, c1.ovexcv(27))) {
                    voq(ip, voqr(27)) = f1;
                }
            }
        }
    }

    // water level
    if (oqproc(51)) {
        test(10, {51, voqr(51), c3.jwlv2});
        if (c2.varwlv) {
            interpolate_wet(&compda(1, c3.jwlv2), 51, voqr(51));
        } else {
            fill(voqr(51), 0.F);
        }
        for (int ip = 1; ip <= mip; ++ip) {
            const float f1 = voq(ip, voqr(51));
            if (!eqreal(m, io, f1, c1.ovexcv(51))) {
                voq(ip, voqr(51)) = f1 + c3.wlev;
            }
        }
    }

    // bottom level
    if (oqproc(52)) {
        test(10, {52, voqr(52), c3.jbotlv});
        interpolate_wet(&compda(1, c3.jbotlv), 52, voqr(52));
    }

    // user coordinates of the locations
    for (int ip = 1; ip <= mip; ++ip) {
        const float xp1 = voq(ip, ivxp);
        if (!eqreal(m, io, xp1, c1.ovexcv(1))) {
            voq(ip, ivxp) = xp1 + c2.xoffs;
        }
        const float yp1 = voq(ip, ivyp);
        if (!eqreal(m, io, yp1, c1.ovexcv(2))) {
            voq(ip, ivyp) = yp1 + c2.yoffs;
        }
    }

    if (!par.parll) {
        return;
    }

    // in case of parallel run, mark location points inside own subdomain
    if (c2.optg != 5) {
        int ihlx = 0;
        int ihly = 0;
        if (rtype != "BLKV") {
            ihlx = model::MParall::ihalox;
            ihly = model::MParall::ihaloy;
        } else {
            ihlx = 2;
            ihly = 2;
        }
        int ixb = 1 + ihlx;
        if (par.lmxf) {
            ixb = 1;
        }
        int ixe = c3.mxc - ihlx;
        if (par.lmxl) {
            ixe = c3.mxc;
        }
        int iyb = 1 + ihly;
        if (par.lmyf) {
            iyb = 1;
        }
        int iye = c3.myc - ihly;
        if (par.lmyl) {
            iye = c3.myc;
        }
        for (int ip = 1; ip <= mip; ++ip) {
            int ix = static_cast<int>(xc(ip));
            int iy = static_cast<int>(yc(ip));
            const auto rval1 = static_cast<float>(ix);
            const auto rval2 = static_cast<float>(iy);
            if (!eqreal(m, io, xc(ip), rval1) || eqreal(m, io, xc(ip), 0.F) || rtype == "BLKV") {
                ix = ix + 1;
            }
            if (!eqreal(m, io, yc(ip), rval2) || eqreal(m, io, yc(ip), 0.F) || rtype == "BLKV") {
                iy = iy + 1;
            }
            if (ix >= ixb && ix <= ixe && iy >= iyb && iy <= iye) {
                ionod(ip) = par.inode;
            }
        }
    } else {
        // Without METIS SWAN marks no vertices of its own subdomain, except
        // for BLKV output at the computational grid, which includes ghost
        // nodes as required by Paraview.
        if (od.lcompgrd && rtype == "BLKV") {
            for (int ip = 1; ip <= mip; ++ip) {
                ionod(ip) = par.inode;
            }
        }
        if (!od.lcompgrd) {
            // Without METIS, SWAN counts none of the vertices as its own.
            constexpr int nownv = 0;
            int nref = 0;
            int iostat = -1;
            auto& filenm = m.ocpcomm2.filenm;
            filenm = "output.set";
            // append node number to FILENM
            const auto ilpos = static_cast<int>(filenm.view().find(' '));
            fortran::write_internal(filenm.span(ilpos + 1, ilpos + 4), "('-',I3.3)") << par.inode;
            for_(m, io, nref, filenm, "UU", iostat);
            if (stpnow(m, io)) {
                return;
            }
            io.write_unformatted(nref) << irq << nownv;
            for (int ip = 1; ip <= mip; ++ip) {
                const int kv = kvert[static_cast<std::size_t>(ip) - 1];
                int ivertp = -1;
                if (kv > 0) {
                    ivertp = m.swangriddata.ivertg(kv);
                }
                if (ionod(ip) == par.inode) {
                    io.write_unformatted(nref) << ip << ivertp;
                }
            }
        }
    }
}

}  // namespace barracuda::swan
