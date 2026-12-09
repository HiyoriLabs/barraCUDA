// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "numerics/swtrcf.hpp"

#include <cstdlib>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/unported.hpp"
#include "grid/swancrossobstacle.hpp"
#include "grid/tcross.hpp"
#include "mathlib/math.hpp"
#include "model/mesh.hpp"
#include "model/sweep_arrays.hpp"
#include "numerics/reflect.hpp"
#include "service/degcnv.hpp"
#include "service/gammaf.hpp"

namespace barracuda::swan {

namespace {

// The unstructured grid of SWTRCF's module state (model/mesh.hpp): the
// host's, or on a device the launch's.
model::HostMesh mesh_of(model::Modules& m) {
    return model::HostMesh(m);
}
#ifdef __CUDACC__
__device__ model::DeviceMesh mesh_of(model::Sweep& /*m*/) {
    return model::device_mesh();
}
#endif

// SWTRCF for the module type M: model::Modules on the host, whose instance is
// the host's SWTRCF, and model::Sweep on a device. model::obstacle gives
// either the obstacle, model::ebig either SwanIEM's EBIG, and mesh_of either
// unstructured grid. nvcc makes no device code of the host's instance, whose
// calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swtrcf_body(M& m, fortran::Io& io, const float* dep2_, const float* wlev2_,
                              const float* chs_, const int* link_, float* obredf_,
                              const float* ac2_, float* reflso_, const int* kgrpnt_,
                              const float* xcgrid_, const float* ycgrid_, const float* cax_,
                              const float* cay_, const float* rdx_, const float* rdy_,
                              const bool* anybin_, const float* spcsig_, const float* spcdir_,
                              const float* cgo_, const float* kwave_, const float* hss2_,
                              const float* tss2_, const float* dss2_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWTRCF");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> wlev2(wlev2_, {mcgrd});
    const fortran::ArrayView<const float, 1> chs(chs_, {mcgrd});
    const fortran::ArrayView<const int, 1> link(link_, {2});
    const fortran::ArrayView<float, 3> obredf(obredf_, {mdc, msc, 2});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 2> reflso(reflso_, {mdc, msc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<const float, 1> hss2(hss2_, {mcgrd});
    const fortran::ArrayView<const float, 1> tss2(tss2_, {mcgrd});
    const fortran::ArrayView<const float, 1> dss2(dss2_, {mcgrd});
    const float pi = c3.pi;
    const int itest = m.ocpcomm4.itest;
    const int printf = m.ocpcomm4.printf;
    const int prtest = m.ocpcomm4.prtest;
    const bool testfl = m.swcomm4.testfl;
    const int mxf = m.m_parall.mxf;
    const int myf = m.m_parall.myf;

    float x1 = 0.F;
    float y1 = 0.F;
    float x2 = 0.F;
    float y2 = 0.F;
    float x3 = 0.F;
    float y3 = 0.F;
    float x4 = 0.F;
    float y4 = 0.F;
    fortran::Fixed<float, 2> xv;
    fortran::Fixed<float, 2> yv;
    fortran::Fixed<float, 2> xobs;
    fortran::Fixed<float, 2> yobs;
    fortran::Automatic<float, 2> trcf({msc, mdc});
    // TCROSS's verdict on whether grid point 1 lies on the obstacle, which
    // SWTRCF does not use.
    bool xonobst = false;

    bool refltst = true;
    for (int ilink = 1; ilink <= 2; ++ilink) {
        // default transmission coefficient
        trcf.fill(1.F);
        const int nmpo = link(ilink);
        if (nmpo == 0) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { obredf(id, is, ilink) = 1.F; });
            continue;
        }
        // incoming wave height
        float hsin = chs(c3.kcgrd(ilink + 1));
        if (hsin < 0.1E-4F) {
            hsin = 0.1E-4F;
        }
        const auto& cobst = model::obstacle(m, nmpo);

        // in case of freeboard dependent transmission/reflection
        const int lfree = cobst.fbtyp1;
        const int lquay = cobst.fbtyp2;
        float hgt = 0.F;
        float wathig = 0.F;
        float fvh = 0.F;
        float fbt = 0.F;
        float fbr = 0.F;
        if (lfree == 1) {
            hgt = cobst.fbcoef(1);
            const float gamt = cobst.fbcoef(2);
            const float gamr = cobst.fbcoef(3);
            // compute relative freeboard
            wathig = (hgt - wlev2(c3.kcgrd(1))) - c3.wlev;
            fvh = wathig / hsin;
            // compute freeboard dependent transmission/reflection factors
            // NOTE: these factors only to be applied to constant coeffs
            fbt = 0.5F * (1.F - math::tanh((2.F * fvh) / gamt));
            fbr = 0.5F * (1.F + math::tanh((2.F * fvh) / gamr));
            if (testfl) {
                io.write(prtest,
                         "(' test FREEB  ', 2X, 3I5, ' dam level=', F6.2,"
                         "' FVH=', F6.2, ' FBT=', F6.2, ' FBR=', F6.2)")
                    << c3.ixcgrd(1) + mxf - 2 << c3.iycgrd(1) + myf - 2 << ilink << hgt << fvh
                    << fbt << fbr;
            }
            if (lquay == 1) {
                if (dep2(c3.kcgrd(ilink + 1)) < dep2(c3.kcgrd(1))) {
                    fbt = 99999.F;
                    fbr = 0.F;
                }
                if (testfl && itest >= 140) {
                    io.write(prtest, "(8X, I3, 4E12.4)")
                        << ilink << dep2(c3.kcgrd(ilink + 1)) << dep2(c3.kcgrd(1)) << fbt << fbr;
                }
            }
        } else {
            fbt = 1.F;
            fbr = 1.F;
        }
        const int itras = cobst.trtype;
        if (itras == 0) {
            // constant transmission coefficient
            // User defined transmission coefficient concerns ratio of
            // wave heights, so
            // swanser.f:3113: minss, 1. the source.
            const float obhkt = fortran::minss(fbt * cobst.trcoef(1), 1.F);
            trcf(1, 1) = obhkt * obhkt;
        } else if (itras == 1) {
            // transmission coefficient according to Goda and Seelig
            hgt = cobst.trcoef(1);
            const float ogam = cobst.trcoef(2);
            const float obet = cobst.trcoef(3);
            // level of dam above the water surface (freeboard)
            wathig = (hgt - wlev2(c3.kcgrd(1))) - c3.wlev;

            // *** Here the transmission coeff. is that of Goda and Seelig ***
            fvh = wathig / hsin;
            const float alow = -obet - ogam;
            const float bupl = ogam - obet;

            if (fvh < alow) {
                fvh = alow;
            }
            if (fvh > bupl) {
                fvh = bupl;
            }
            const float obhkt = 0.5F * (1.F - math::sin((pi * (fvh + obet)) / (2.F * ogam)));
            if (testfl) {
                io.write(prtest,
                         "(' test SWTRCF ', 2X, 3I5, ' dam level=', F6.2,"
                         "' depth=', F6.2, ' Hs=', F6.2, ' transm=', F6.3)")
                    << c3.ixcgrd(1) + mxf - 2 << c3.iycgrd(1) + myf - 2 << ilink << hgt << wathig
                    << hsin << obhkt;
            }
            if (testfl && itest >= 140) {
                io.write(prtest, "(8X, 5E12.4)") << ogam << obet << alow << bupl << fvh;
            }

            // Formulation of Goda/Seelig concerns ratio of waveheights.
            // Here we use action density, so
            trcf(1, 1) = obhkt * obhkt;
        } else if (itras == 2) {
            // d'Angremond and Van der Meer formulae (1996)
            hgt = cobst.trcoef(1);
            const float slope = cobst.trcoef(2);
            const float bk = cobst.trcoef(3);

            // level of dam above the water surface
            wathig = (hgt - wlev2(c3.kcgrd(1))) - c3.wlev;

            // compute peak frequency of incoming wave
            float emax = 0.F;
            int isigm = -1;
            for (int is = 1; is <= msc; ++is) {
                float etd = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    etd = etd + ((spcsig(is) * ac2(id, is, c3.kcgrd(ilink + 1))) * c3.ddir);
                }
                if (etd > emax) {
                    emax = etd;
                    isigm = is;
                }
            }
            if (isigm <= 0) {
                isigm = msc;
            }
            const float tp = (2.F * pi) / spcsig(isigm);

            // compute breaker parameter
            // swanser.f:3169: maxss, 1.E-8 the source.
            const float l0p = fortran::maxss((1.5613F * tp) * tp, 1.E-8F);
            const float xi0p = math::tan((slope * pi) / 180.F) / math::sqrt(hsin / l0p);

            // compute transmission coefficient
            fvh = wathig / hsin;
            const float bvh = bk / hsin;
            float obhkt = 0.F;
            if (bvh == 0.F) {
                obhkt = -(0.40F * fvh);
                if (obhkt < 0.075F) {
                    obhkt = 0.075F;
                }
                if (obhkt > 0.900F) {
                    obhkt = 0.9F;
                }
            } else if (bvh < 8.F) {
                obhkt = -(0.40F * fvh) +
                        ((0.64F * math::pow(bvh, -0.31F)) * (1.F - math::exp(-(0.50F * xi0p))));
                if (obhkt < 0.075F) {
                    obhkt = 0.075F;
                }
                if (obhkt > 0.900F) {
                    obhkt = 0.9F;
                }
            } else if (bvh > 12.F) {
                obhkt = -(0.35F * fvh) +
                        ((0.51F * math::pow(bvh, -0.65F)) * (1.F - math::exp(-(0.41F * xi0p))));
                if (obhkt > 0.93F - (0.006F * bvh)) {
                    obhkt = 0.93F - (0.006F * bvh);
                }
                if (obhkt < 0.05F) {
                    obhkt = 0.05F;
                }
            } else {
                // linear interpolation
                float fac1 = -(0.40F * fvh) + ((0.64F * math::pow(8.F, -0.31F)) *
                                               (1.F - math::exp(-(0.50F * xi0p))));
                if (fac1 < 0.075F) {
                    fac1 = 0.075F;
                }
                if (fac1 > 0.900F) {
                    fac1 = 0.9F;
                }
                float fac2 = -(0.35F * fvh) + ((0.51F * math::pow(12.F, -0.65F)) *
                                               (1.F - math::exp(-(0.41F * xi0p))));
                if (fac2 < 0.050F) {
                    fac2 = 0.050F;
                }
                if (fac2 > 0.858F) {
                    fac2 = 0.858F;
                }
                obhkt = ((3.F * fac1) - (2.F * fac2)) + ((bvh * (fac2 - fac1)) / 4.F);
            }
            if (c2.optg != 5) {
                x1 = xcgrid(c3.ixcgrd(1), c3.iycgrd(1)) + c2.xoffs;
                y1 = ycgrid(c3.ixcgrd(1), c3.iycgrd(1)) + c2.yoffs;
            } else {
                const auto g = mesh_of(m);
                x1 = g.xcugrd(g.vs(1)) + c2.xoffs;
                y1 = g.ycugrd(g.vs(1)) + c2.yoffs;
            }
            io.write(printf,
                     "(' Transmission: ', 2X, 2F12.4, I5, ' dam level=',F6.2,"
                     "' board=', F6.2, ' Hs=', F6.2, ' Tp=', F6.2,"
                     "' Xi0p=', F6.3, ' Kt=', F6.3)")
                << x1 << y1 << ilink << hgt << wathig << hsin << math::sqrt(l0p / 1.5613F) << xi0p
                << obhkt;
            if (testfl && itest >= 140) {
                io.write(prtest, "(8X, 5E12.4)")
                    << math::tan((slope * pi) / 180.F) << fvh << bvh << l0p << xi0p;
            }

            // Formulation of d'Angremond concerns ratio of waveheights
            // Here we use action density, so
            trcf(1, 1) = obhkt * obhkt;
        } else if (itras == 11) {
            // frequency dependent transmission coefficients
            // user defined values concerns ratio of wave heights, so
            fortran::do_concurrent(1, msc, [&](int is) {
                const float obhkt = cobst.trcf1d(is);
                trcf(is, 1) = obhkt * obhkt;
            });
        } else if (itras == 12) {
            // frequency and direction dependent transmission coefficients
            // user defined values concerns ratio of wave heights, so
            fortran::do_concurrent(1, msc, 1, mdc, [&](int is, int id) {
                const float obhkt = cobst.trcf2d(id, is);
                trcf(is, id) = obhkt * obhkt;
            });
        }

        // assign values to array OBREDF
        if (itras == 11) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { obredf(id, is, ilink) = trcf(is, 1); });
        } else if (itras == 12) {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { obredf(id, is, ilink) = trcf(is, id); });
        } else {
            fortran::do_concurrent(1, mdc, 1, msc,
                                   [&](int id, int is) { obredf(id, is, ilink) = trcf(1, 1); });
        }

        // reflection and FIG energy
        const int lrefl = cobst.rftyp1;
        const int ifig = cobst.igtyp;
        if (lrefl > 0 || ifig != 0) {
            // check crossing with obstacle
            bool crosses = false;
            if (c2.optg != 5) {
                // determine grid points (X1,Y1) and (X2,Y2) of link
                const int icc = c3.kcgrd(1);
                int icgrd = 0;
                if (icc > 1) {
                    x1 = xcgrid(c3.ixcgrd(1), c3.iycgrd(1));
                    y1 = ycgrid(c3.ixcgrd(1), c3.iycgrd(1));
                    if (kgrpnt(c3.ixcgrd(ilink + 1), c3.iycgrd(ilink + 1)) > 1) {
                        x2 = xcgrid(c3.ixcgrd(ilink + 1), c3.iycgrd(ilink + 1));
                        y2 = ycgrid(c3.ixcgrd(ilink + 1), c3.iycgrd(ilink + 1));
                        icgrd = c3.kcgrd(ilink + 1);
                    }
                }
                if (icgrd == 0) {
                    continue;
                }
                // select obstacle side crossing the grid link
                x3 = cobst.xcrp(1);
                y3 = cobst.ycrp(1);
                const int numcor = cobst.ncrpts;
                for (int jp = 2; jp <= numcor; ++jp) {
                    x4 = cobst.xcrp(jp);
                    y4 = cobst.ycrp(jp);
                    if (tcross(m, io, x1, x2, x3, x4, y1, y2, y3, y4, xonobst)) {
                        crosses = true;
                        break;
                    }
                    x3 = x4;
                    y3 = y4;
                }
            } else {
                const auto g = mesh_of(m);
                // determine begin and end points of link (unstructured)
                x1 = g.xcugrd(g.vs(1));
                y1 = g.ycugrd(g.vs(1));
                x2 = g.xcugrd(g.vs(ilink + 1));
                y2 = g.ycugrd(g.vs(ilink + 1));
                xv(1) = x1;
                yv(1) = y1;
                xv(2) = x2;
                yv(2) = y2;
                // select obstacle side crossing the grid link
                x3 = cobst.xcrp(1);
                y3 = cobst.ycrp(1);
                xobs(1) = x3;
                yobs(1) = y3;
                for (int jp = 2; jp <= cobst.ncrpts; ++jp) {
                    x4 = cobst.xcrp(jp);
                    y4 = cobst.ycrp(jp);
                    xobs(2) = x4;
                    yobs(2) = y4;
                    if (swancrossobstacle(m, io, xv.data(), yv.data(), xobs.data(), yobs.data())) {
                        crosses = true;
                        break;
                    }
                    x3 = x4;
                    y3 = y4;
                    xobs(1) = x3;
                    yobs(1) = y3;
                }
            }
            // no crossing found, skip procedure
            if (!crosses) {
                continue;
            }

            if (lrefl > 0) {
                // reflections are activated
                const float sqrtref = fbr * cobst.rfcoef(1);
                float reflcoef = sqrtref * sqrtref;
                const int lrefdiff = cobst.rftyp2;
                const float pown = cobst.rfcoef(2);
                const float fd1 = cobst.rfcoef(3);
                const float fd2 = cobst.rfcoef(4);
                const float fd3 = cobst.rfcoef(5);
                const float fd4 = cobst.rfcoef(6);
                const int lrfrd = cobst.rftyp3;
                if (c3.lsrfb && m.swaniem.ntf > 0) {
                    // impose bound ig components at obstacle
                    reflect(m, io, model::ebig(m), reflso_, x1, y1, x2, y2, x3, y3, x4, y4, cax_,
                            cay_, rdx_, rdy_, ilink, reflcoef, lrefdiff, pown, anybin_, lrfrd,
                            spcsig_, spcdir_, fd1, fd2, fd3, fd4, obredf_, refltst);
                } else {
                    reflect(m, io, ac2_, reflso_, x1, y1, x2, y2, x3, y3, x4, y4, cax_, cay_, rdx_,
                            rdy_, ilink, reflcoef, lrefdiff, pown, anybin_, lrfrd, spcsig_, spcdir_,
                            fd1, fd2, fd3, fd4, obredf_, refltst);
                }
            }

            if (ifig != 0) {
                // compute seaward-radiated FIG source energy and
                // add to right hand side of matrix
                const float x = x4 - x3;
                const float y = y4 - y3;
                if (eqreal(m, io, x, 0.F) && eqreal(m, io, y, 0.F)) {
                    continue;
                }
                // sign of inner product with normal finds position
                // of (X1,Y1) with respect to obstacle line
                const float sdet = (y * (x1 - x3)) - (x * (y1 - y3));
                if (!(sdet < 0.F)) {
                    continue;
                }
                // direction of normal pointing outwards from the obstacle,
                // i.e. towards point (X1,Y1)
                const float bnorm = math::atan2(y, x) + (0.5F * pi);
                const float alpha = cobst.igcoef(1);
                float hss = 0.F;
                if (c2.varhss) {
                    hss = hss2(c3.kcgrd(1));
                } else {
                    hss = cobst.igcoef(2);
                }
                float tss = 0.F;
                if (c2.vartss) {
                    tss = tss2(c3.kcgrd(1));
                } else {
                    tss = cobst.igcoef(3);
                }
                float dss = 0.F;
                if (c2.vardss) {
                    dss = dss2(c3.kcgrd(1));
                } else {
                    dss = cobst.igcoef(4);
                }
                float ms = cobst.igcoef(5);
                if (!(dss != -999.F)) {
                    ms = 0.F;
                }
                // DSS is incoming sea-swell direction
                dss = dss + 180.F;
                float ssth = (pi * degcnv(m, io, dss)) / 180.F;
                // limit sea-swell direction to range [normal-90,normal+90]
                // swanser.f:3379 and 3380: maxss and minss, the bounds the sources.
                ssth = fortran::maxss(ssth, (-0.5F * pi) + bnorm);
                ssth = fortran::minss(ssth, (0.5F * pi) + bnorm);
                // compute outgoing sea-swell direction (specular reflection)
                const float tout = (2.F * bnorm) - ssth;
                float ctot = 0.F;
                if (ms < 12.F) {
                    const float gamma1 = gammaf(m, io, (0.5F * ms) + 1.F);
                    const float gamma2 = gammaf(m, io, (0.5F * ms) + 0.5F);
                    ctot = gamma1 / (math::sqrt(pi) * gamma2);
                } else {
                    ctot = math::sqrt((0.5F * ms) / pi) / (1.F - (0.25F / ms));
                }
                const float aig = hss * (tss * tss);
                const float acoef = (1.2F * (alpha * alpha)) * ((aig / 4.F) * (aig / 4.F));
                // The frequencies at once, each adding to its own bins.
                fortran::do_concurrent(1, msc, [&](int is) {
                    // factor to convert back to N(sigma,theta)
                    const float sig = spcsig(is);
                    // shoaling factor
                    const float sfac =
                        (kwave(is, 1) * (c3.grav * c3.grav)) / (cgo(is, 1) * spcsig(is));
                    // frequency distribution for FIG source
                    const float frqd = cobst.igfrqd(is);
                    // FIG source contribution according to the
                    // parametrization of Ardhuin et al. (2014)
                    const float figs = ((acoef * sfac) * frqd) / sig;
                    for (int id = 1; id <= mdc; ++id) {
                        const float acos = std::abs(math::cos(0.5F * (spcdir(id, 1) - tout)));
                        float cdir = 0.F;
                        if (!(ms != 0.F)) {
                            cdir = 1.F / pi;
                        } else if (math::cos(bnorm - spcdir(id, 1)) > 0.F) {
                            // swanser.f:3405: maxss, 1.E-10 the source.
                            cdir = ctot * fortran::maxss(math::pow(acos, ms), 1.E-10F);
                        } else {
                            cdir = 0.F;
                        }
                        const float figsrc = cdir * figs;
                        if (anybin(id, is)) {
                            // only FIG energy away from obstacle is
                            // taken into account
                            if (math::cos(bnorm - spcdir(id, 1)) > 0.F) {
                                reflso(id, is) =
                                    reflso(id, is) + (figsrc * ((rdx(ilink) * cax(id, is, 1)) +
                                                                (rdy(ilink) * cay(id, is, 1))));
                            }
                        }
                    }
                });
            }
        }

        if (itest >= 120) {
            io.write(prtest, "(' SWTRCF: Point=', 2I5, ' NMPO  = ', I5, ' transm ', F8.3)")
                << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1 << nmpo << trcf(1, 1);
        }
    }
    if (!refltst) {
        msgerr(m, io, 3, "Kt^2 + Kr^2 > 1 ");
        if (itest < 50) {
            io.write(prtest, "(' Kt^2 + Kr^2 > 1 in grid point:', 2I4)")
                << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1;
        }
    }
}

}  // namespace

void swtrcf(model::Modules& m, fortran::Io& io, const float* dep2_, const float* wlev2_,
            const float* chs_, const int* link_, float* obredf_, const float* ac2_, float* reflso_,
            const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_, const float* cax_,
            const float* cay_, const float* rdx_, const float* rdy_, const bool* anybin_,
            const float* spcsig_, const float* spcdir_, const float* cgo_, const float* kwave_,
            const float* hss2_, const float* tss2_, const float* dss2_) {
    swtrcf_body(m, io, dep2_, wlev2_, chs_, link_, obredf_, ac2_, reflso_, kgrpnt_, xcgrid_,
                ycgrid_, cax_, cay_, rdx_, rdy_, anybin_, spcsig_, spcdir_, cgo_, kwave_, hss2_,
                tss2_, dss2_);
}

#if defined(__CUDACC__)
// SWTRCF stays out of line, so that on a device the registers and local
// memory it needs don't weigh on the sweep at the points without obstacles.
__attribute__((noinline)) __device__ void swtrcf(
    model::Sweep& m, fortran::Io& io, const float* dep2_, const float* wlev2_, const float* chs_,
    const int* link_, float* obredf_, const float* ac2_, float* reflso_, const int* kgrpnt_,
    const float* xcgrid_, const float* ycgrid_, const float* cax_, const float* cay_,
    const float* rdx_, const float* rdy_, const bool* anybin_, const float* spcsig_,
    const float* spcdir_, const float* cgo_, const float* kwave_, const float* hss2_,
    const float* tss2_, const float* dss2_) {
    swtrcf_body(m, io, dep2_, wlev2_, chs_, link_, obredf_, ac2_, reflso_, kgrpnt_, xcgrid_,
                ycgrid_, cax_, cay_, rdx_, rdy_, anybin_, spcsig_, spcdir_, cgo_, kwave_, hss2_,
                tss2_, dss2_);
}
#endif

}  // namespace barracuda::swan
