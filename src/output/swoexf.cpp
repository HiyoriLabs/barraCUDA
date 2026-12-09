// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoexf.hpp"

#include <algorithm>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void swoexf(model::Modules& m, fortran::Io& io, int mip, const float* xc_, const float* yc_,
            const int* voqr_, float* voq_, const float* ac2_, const float* dep2_,
            const float* spcsig_, float* wk_, float* cg_, const float* spcdir_, float* ne_,
            float* ned_, const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_,
            const float* hs_, const int* ionod_) {
    static int ient = 0;
    strace(m, io, ient, "SWOEXF");
    const auto& c1 = m.swcomm1;
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& par = m.m_parall;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<const float, 1> xc(xc_, {mip});
    const fortran::ArrayView<const float, 1> yc(yc_, {mip});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<float, 2> voq(voq_, {mip, assumed});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {c3.mdc, c3.msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {c3.mdc, 6});
    const fortran::ArrayView<const float, 1> ne(ne_, {assumed});
    const fortran::ArrayView<const float, 1> ned(ned_, {assumed});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 1> hs(hs_, {c3.mcgrd});
    const fortran::ArrayView<const int, 1> ionod(ionod_, {assumed});

    constexpr int ivtype = 20;
    const auto exception = [&](int ip) {
        voq(ip, voqr(ivtype)) = c1.ovexcv(ivtype);
        voq(ip, voqr(ivtype) + 1) = c1.ovexcv(ivtype);
    };
    const auto dry = [&](int ind) { return dep2(ind) <= c3.depmin || !(hs(ind) != 0.F); };
    // SWAN sets SXLO and SXUP only off the grid lines in x, SYLO and SYUP
    // only off those in y (never in 1D), and keeps them from one location to
    // the next; the test write prints them regardless. Before a location
    // sets them their value is undefined, here zero.
    float sxlo = 0.F;
    float sxup = 0.F;
    float sylo = 0.F;
    float syup = 0.F;
    for (int ip = 1; ip <= mip; ++ip) {
        const float dep = voq(ip, voqr(4));
        if (dep <= 0.F || eqreal(m, io, dep, c1.ovexcv(4))) {
            exception(ip);
            continue;
        }
        if (c4.kreptx == 0 && (xc(ip) < -0.01F || xc(ip) > static_cast<float>(mxc - 1) + 0.01F)) {
            exception(ip);
            continue;
        }
        if (yc(ip) < -0.01F || yc(ip) > static_cast<float>(myc - 1) + 0.01F) {
            exception(ip);
            continue;
        }
        if (par.parll && ionod(ip) != par.inode) {
            exception(ip);
            continue;
        }
        float fx = 0.F;
        float fy = 0.F;
        int jx = fortran::nint(xc(ip));
        float rrdi = 1.F;
        bool onx = false;
        int jxlo = 0;
        int jxup = 0;
        if (c4.kreptx == 0 && jx == 0) {
            jxlo = 1;
            jxup = 2;
            jx = 1;
            sxup = xc(ip);
            sxlo = 1.F - sxup;
        } else if (c4.kreptx == 0 && jx == mxc - 1) {
            jxlo = mxc - 1;
            jxup = mxc;
            sxlo = static_cast<float>(mxc - 1) - xc(ip);
            sxup = 1.F - sxlo;
            jx = jx + 1;
        } else if (xc(ip) < static_cast<float>(jx) - 0.01F) {
            jxlo = jx;
            jxup = jx + 1;
            sxlo = static_cast<float>(jx) - xc(ip);
            sxup = 1.F - sxlo;
            jx = jx + 1;
        } else if (xc(ip) > static_cast<float>(jx) + 0.01F) {
            jxlo = jx + 1;
            jxup = jx + 2;
            sxup = xc(ip) - static_cast<float>(jx);
            sxlo = 1.F - sxup;
            jx = jx + 1;
        } else {
            jxlo = jx;
            jxup = jx + 2;
            rrdi = 0.5F;
            jx = jx + 1;
            onx = true;
        }
        if (c4.kreptx > 0) {
            jx = 1 + fortran::modulo(jx - 1, mxc);
            jxlo = 1 + fortran::modulo(jxlo - 1, mxc);
            jxup = 1 + fortran::modulo(jxup - 1, mxc);
        }
        int jy = 0;
        int jylo = 0;
        int jyup = 0;
        float rrdj = 0.F;
        bool ony = false;
        if (c3.oned) {
            jylo = 1;
            jyup = 1;
            jy = 1;
            rrdj = 0.F;
            ony = true;
        } else {
            jy = fortran::nint(yc(ip));
            rrdj = 1.F;
            ony = false;
            if (jy == 0) {
                jylo = 1;
                jyup = 2;
                jy = 1;
                syup = yc(ip);
                sylo = 1.F - syup;
            } else if (jy == myc - 1) {
                jylo = myc - 1;
                jyup = myc;
                sylo = static_cast<float>(myc - 1) - yc(ip);
                syup = 1.F - sylo;
                jy = jy + 1;
            } else if (yc(ip) < static_cast<float>(jy) - 0.01F) {
                jylo = jy;
                jyup = jy + 1;
                sylo = static_cast<float>(jy) - yc(ip);
                syup = 1.F - sylo;
                jy = jy + 1;
            } else if (yc(ip) > static_cast<float>(jy) + 0.01F) {
                jylo = jy + 1;
                jyup = jy + 2;
                syup = yc(ip) - static_cast<float>(jy);
                sylo = 1.F - syup;
                jy = jy + 1;
            } else {
                jylo = jy;
                jyup = jy + 2;
                rrdj = 0.5F;
                jy = jy + 1;
                ony = true;
            }
        }
        const int ind1 = kgrpnt(jxlo, jylo);
        const int ind2 = kgrpnt(jxup, jylo);
        const int ind3 = kgrpnt(jxup, jyup);
        const int ind4 = kgrpnt(jxlo, jyup);
        const int ind5 = kgrpnt(jxlo, jy);
        const int ind6 = kgrpnt(jxup, jy);
        const int ind7 = kgrpnt(jx, jylo);
        const int ind8 = kgrpnt(jx, jyup);
        const int ind9 = kgrpnt(jx, jy);
        if (ony ? (dry(ind5) || dry(ind6)) : (dry(ind1) || dry(ind2) || dry(ind3) || dry(ind4))) {
            exception(ip);
            continue;
        }
        if (onx ? (dry(ind7) || dry(ind8)) : (dry(ind1) || dry(ind2) || dry(ind3) || dry(ind4))) {
            exception(ip);
            continue;
        }
        float ddi = 0.F;
        float dxi = 0.F;
        float dyi = 0.F;
        if (ony) {
            ddi = rrdi * (dep2(ind6) - dep2(ind5));
            dxi = rrdi * (xcgrid(jxup, jy) - xcgrid(jxlo, jy));
            dyi = rrdi * (ycgrid(jxup, jy) - ycgrid(jxlo, jy));
        } else {
            ddi = rrdi * (syup * (dep2(ind3) - dep2(ind4)) + sylo * (dep2(ind2) - dep2(ind1)));
            dxi = rrdi * (syup * (xcgrid(jxup, jyup) - xcgrid(jxlo, jyup)) +
                          sylo * (xcgrid(jxup, jylo) - xcgrid(jxlo, jylo)));
            dyi = rrdi * (syup * (ycgrid(jxup, jyup) - ycgrid(jxlo, jyup)) +
                          sylo * (ycgrid(jxup, jylo) - ycgrid(jxlo, jylo)));
        }
        float ddj = 0.F;
        float dxj = 0.F;
        float dyj = 0.F;
        if (onx) {
            ddj = rrdj * (dep2(ind8) - dep2(ind7));
            dxj = rrdj * (xcgrid(jx, jyup) - xcgrid(jx, jylo));
            dyj = rrdj * (ycgrid(jx, jyup) - ycgrid(jx, jylo));
        } else {
            ddj = rrdj * (sxup * (dep2(ind3) - dep2(ind2)) + sxlo * (dep2(ind4) - dep2(ind1)));
            dxj = rrdj * (sxup * (xcgrid(jxup, jyup) - xcgrid(jxup, jylo)) +
                          sxlo * (xcgrid(jxlo, jyup) - xcgrid(jxlo, jylo)));
            dyj = rrdj * (sxup * (ycgrid(jxup, jyup) - ycgrid(jxup, jylo)) +
                          sxlo * (ycgrid(jxlo, jyup) - ycgrid(jxlo, jylo)));
        }
        if (c4.kspher > 0) {
            const float cslat = math::cos(c3.degrad * (c2.yoffs + ycgrid(jx, jy)));
            dxi = dxi * c4.lendeg * cslat;
            dyi = dyi * c4.lendeg;
            dxj = dxj * c4.lendeg * cslat;
            dyj = dyj * c4.lendeg;
        }
        float dix = 0.F;
        float diy = 0.F;
        float djx = 0.F;
        float djy = 0.F;
        if (jxup == jxlo && jyup == jylo) {
            dix = 0.F;
            diy = 0.F;
            djx = 0.F;
            djy = 0.F;
        } else if (jxup == jxlo) {
            const float ds2 = dxj * dxj + dyj * dyj;
            dix = 0.F;
            diy = 0.F;
            djx = dxj / ds2;
            djy = dyj / ds2;
        } else if (jyup == jylo) {
            const float ds2 = dxi * dxi + dyi * dyi;
            dix = dxi / ds2;
            diy = dyi / ds2;
            djx = 0.F;
            djy = 0.F;
        } else {
            const float ddet = dxi * dyj - dxj * dyi;
            dix = dyj / ddet;
            diy = -(dxj / ddet);
            djx = -(dyi / ddet);
            djy = dxi / ddet;
        }
        const float ddx = ddi * dix + ddj * djx;
        const float ddy = ddi * diy + ddj * djy;
        if (itest >= 80 || c4.ioutes >= 20) {
            io.write(prtest, "(' SWOEXF ', 5I6, 2X, 4F7.4, 2X, 4E12.4)")
                << ip << jxlo << jxup << jylo << jyup << sxlo << sxup << sylo << syup << dix << diy
                << djx << djy;
        }
        const float deploc = voq(ip, voqr(4));
        kscip1(m, io, c3.msc, spcsig_, deploc, wk_, cg_, ne_, ned_);
        if (itest >= 100 || c4.ioutes >= 20) {
            io.write(prtest, "(' depth & gradient ', 4(1X,F9.4))") << deploc << ddx << ddy;
            for (int is = 1; is <= std::min(c3.msc, 20); ++is) {
                io.write(prtest, "(' i, SPCSIG, N, Nd ', I2, 3(1X, E12.4))")
                    << is << spcsig(is) << ne(is) << ned(is);
            }
        }
        for (int id = 1; id <= c3.mdc; ++id) {
            for (int is = 1; is <= c3.msc; ++is) {
                const float sig = spcsig(is);
                float acwav = 0.F;
                if (onx && ony) {
                    acwav = ac2(id, is, ind9);
                } else if (onx) {
                    acwav = sylo * ac2(id, is, ind7) + syup * ac2(id, is, ind8);
                } else if (ony) {
                    acwav = sxlo * ac2(id, is, ind5) + sxup * ac2(id, is, ind6);
                } else {
                    acwav = sxlo * (sylo * ac2(id, is, ind1) + syup * ac2(id, is, ind4)) +
                            sxup * (sylo * ac2(id, is, ind2) + syup * ac2(id, is, ind3));
                }
                const float acwi = ony ? rrdi * (ac2(id, is, ind6) - ac2(id, is, ind5))
                                       : rrdi * (sylo * (ac2(id, is, ind2) - ac2(id, is, ind1)) +
                                                 syup * (ac2(id, is, ind3) - ac2(id, is, ind4)));
                const float acwj = onx ? rrdj * (ac2(id, is, ind8) - ac2(id, is, ind7))
                                       : rrdj * (sxlo * (ac2(id, is, ind4) - ac2(id, is, ind1)) +
                                                 sxup * (ac2(id, is, ind3) - ac2(id, is, ind2)));
                const float acwx = acwi * dix + acwj * djx;
                const float acwy = acwi * diy + acwj * djy;
                const float nax = ne(is) * acwx + ned(is) * ddx * acwav;
                const float nay = ne(is) * acwy + ned(is) * ddy * acwav;
                const float fxadd =
                    -(((spcdir(id, 4) + 1.F) * nax - 0.5F * acwx + spcdir(id, 5) * nay) * sig);
                const float fyadd =
                    -(((spcdir(id, 6) + 1.F) * nay - 0.5F * acwy + spcdir(id, 5) * nax) * sig);
                fx = fx + sig * fxadd;
                fy = fy + sig * fyadd;
            }
        }
        fx = c3.rho * c3.grav * fx * c3.ddir * c3.frintf;
        fy = c3.rho * c3.grav * fy * c3.ddir * c3.frintf;
        voq(ip, voqr(ivtype)) = c1.coscq * fx - c1.sincq * fy;
        voq(ip, voqr(ivtype) + 1) = c1.sincq * fx + c1.coscq * fy;
    }
}

}  // namespace barracuda::swan
