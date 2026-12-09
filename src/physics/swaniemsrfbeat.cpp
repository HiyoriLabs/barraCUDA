// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanIEM.ftn90.

#include "physics/swaniemsrfbeat.hpp"

#include <cstdlib>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void swaniemsrfbeat(model::Modules& m, fortran::Io& io, const float* hs_, const float* ac2_,
                    const float* dep2_, const float* spcdir_, const float* spcsig_,
                    const int* kgrpnt_) {
    using fortran::Bounds;
    const auto& c3 = m.swcomm3;
    auto& iem = m.swaniem;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> hs(hs_, {mcgrd});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    fortran::Array<float, 1> sum0({Bounds(msc)});
    fortran::Array<float, 1> sum1({Bounds(msc)});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanIEMsrfbeat");
    }

    // allocate help arrays
    //
    // SWAN leaves them undefined; the port has zeros. SWAN reads THETAB of
    // land and dry points to compute a direction index it does not use. CGX
    // and KBLX of the west point, and CI1, CI2 and KBLY, are read undefined
    // only when a west point is land or dry.
    fortran::Array<float, 1> cg({Bounds(mcgrd)});
    fortran::Array<float, 1> cgx({Bounds(mcgrd)});
    fortran::Array<float, 1> costb({Bounds(mcgrd)});
    fortran::Array<float, 1> f1({Bounds(mcgrd)});
    fortran::Array<float, 1> f2({Bounds(mcgrd)});
    fortran::Array<float, 1> f3({Bounds(mcgrd)});
    fortran::Array<float, 1> kblx({Bounds(mcgrd)});
    fortran::Array<float, 1> n({Bounds(mcgrd)});
    fortran::Array<float, 1> sintb({Bounds(mcgrd)});
    fortran::Array<float, 1> thetab({Bounds(mcgrd)});
    fortran::Array<float, 1> ut({Bounds(mcgrd)});
    fortran::Array<float, 1> z({Bounds(mcgrd)});

    // set to fixed value for permanently dry points
    // note: the following quantities will be used in finite differences
    cg(1) = 0.F;
    f1(1) = 0.F;
    f2(1) = 0.F;
    costb(1) = 1.F;

    // allocate and initialize array to store bound infragravity wave energy
    if (!iem.ebig.allocated()) {
        iem.ebig.allocate({Bounds(mdc), Bounds(iem.ntf), Bounds(mcgrd)});
    }
    iem.ebig.fill(0.F);

    const float rho = c3.pwind(17);
    const float gamma = c3.psurf(2);

    // frequency resolution
    const float df = (2.F * c3.pi) * iem.dfiem;

    // directional resolution
    const float dth = c3.ddir;
    const float hdth = 0.5F * dth;

    float rval = 0.F;

    // compute group velocity and ratio group velocity over phase velocity in each wet grid point
    for (int ind = 2; ind <= mcgrd; ++ind) {
        const float deploc = dep2(ind);

        if (deploc > c3.depmin) {
            for (int is = 1; is <= msc; ++is) {
                float sum = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    sum = sum + ac2(id, is, ind);
                }
                sum0(is) = ((sum * (spcsig(is) * spcsig(is))) * c3.frintf) * c3.ddir;
            }
            for (int is = 1; is <= msc; ++is) {
                sum1(is) = sum0(is) / spcsig(is);
            }

            float m0 = 0.F;
            for (int is = 1; is <= msc; ++is) {
                m0 = m0 + sum0(is);
            }
            float m1 = 0.F;
            for (int is = 1; is <= msc; ++is) {
                m1 = m1 + sum1(is);
            }

            // compute mean radial frequency based on Tm-1,0 (tail not included)
            float wm = 0.F;
            if (m0 > 1.E-8F && m1 > 1.E-8F) {
                wm = m0 / m1;
            } else {
                wm = 10.F;
            }

            kscip1(m, io, 1, &wm, deploc, &rval, cg.at(ind), n.at(ind), &rval);
        } else {
            // set cg to zero for temporarily dry points
            // note: this will be used in finite differences
            cg(ind) = 0.F;
        }
    }

    float ci1 = 0.F;
    float ci2 = 0.F;
    float kbly = 0.F;

    // compute all bichromatic combinations
    const int jlast = iem.nif - iem.iss(iem.nff);
    for (int j = 1; j <= jlast; ++j) {
        // get first short wave component
        const int is1 = iem.iwt(j);
        const int id1 = iem.itt(j);

        const float sinth1 = spcdir(id1, 3);

        for (int k = j; k <= iem.nif; ++k) {
            // get second short wave component
            const int is2 = iem.iwt(k);
            const int id2 = iem.itt(k);

            const float sinth2 = spcdir(id2, 3);

            // test for maximum low frequency
            const float deltaf = std::abs(iem.freq(is1) - iem.freq(is2));

            if (!(deltaf > 0.F) || deltaf > static_cast<float>(iem.ntf) * df) {
                continue;
            }

            // bichromatic wave characteristics
            const float w1 = iem.freq(is1);
            const float w2 = iem.freq(is2);

            const float w_l = std::abs(w1 - w2);

            // compute some characteristics of bound long waves
            for (int iy = 1; iy <= c3.myc; ++iy) {
                // first grid point (at west boundary)
                const int indf = kgrpnt(1, iy);

                for (int ix = 1; ix <= c3.mxc; ++ix) {
                    const int ind = kgrpnt(ix, iy);
                    const float deploc = dep2(ind);

                    if (ind > 1 && deploc > c3.depmin) {
                        // compute wave numbers and phase velocities
                        float k1 = 0.F;
                        float k2 = 0.F;
                        kscip1(m, io, 1, &w1, deploc, &k1, &rval, &rval, &rval);
                        kscip1(m, io, 1, &w2, deploc, &k2, &rval, &rval, &rval);

                        const float c1 = w1 / k1;
                        const float c2 = w2 / k2;

                        if (ind == indf) {
                            ci1 = c1;
                            ci2 = c2;
                        }

                        // compute wave incidence angles using Snel's law
                        const float theta1 = math::asin((c1 * sinth1) / ci1);
                        const float theta2 = math::asin((c2 * sinth2) / ci2);

                        const float st1 = math::sin(theta1);
                        const float ct1 = math::cos(theta1);
                        const float st2 = math::sin(theta2);
                        const float ct2 = math::cos(theta2);

                        const float dtheta = (theta2 - theta1) + c3.pi;

                        // compute mean sea-swell direction (eq. 5)
                        const float thetam =
                            math::atan(((k1 * st1) + (k2 * st2)) / ((k1 * ct1) + (k2 * ct2)));
                        const float costm = math::cos(thetam);
                        const float sintm = math::sin(thetam);

                        // compute direction of bound wave (eq. 10)
                        thetab(ind) =
                            math::atan(((k1 * st1) - (k2 * st2)) / ((k1 * ct1) - (k2 * ct2)));
                        costb(ind) = math::cos(thetab(ind));
                        sintb(ind) = math::sin(thetab(ind));

                        // compute cross-shore group velocity
                        // note: use the mean direction (not that of bound wave which may lead to
                        // caustics)
                        cgx(ind) = cg(ind) * costm;

                        // compute cross-shore component of bound long wave number
                        const float k_l = math::sqrt(((k1 * k1) + (k2 * k2)) +
                                                     (((2.F * k1) * k2) * math::cos(dtheta)));
                        kblx(ind) = k_l * costb(ind);

                        // compute alongshore component of bound long wave number (constant)
                        if (ind == indf) {
                            kbly = k_l * sintb(ind);
                        }

                        // compute wave group modulation based on SWAN energy (eq. 25)
                        const float e1 = 2.F * math::sqrt(iem.e0(id1, is1) * iem.e0(id2, is2));

                        float ev = ((e1 * hs(ind)) * hs(ind)) / (hs(indf) * hs(indf));

                        // account for reduced modulation by wave breaking (eqs. 25 and 26)
                        const float hmax = gamma * deploc;
                        const float hrel = hmax / hs(ind);
                        const float qb = math::exp(-(hrel * hrel));
                        // SwanIEM.f90:1045: maxss, 1.-Qb the source.
                        ev = ev * fortran::maxss(0.01F, 1.F - qb);

                        // compute radiation stresses with respect to slowly modulated forcing
                        // (eqs. 2-4)
                        const float shatxx = ((n(ind) * ((costm * costm) + 1.F)) - 0.5F) * ev;
                        const float shatxy = ((n(ind) * sintm) * costm) * ev;
                        const float shatyy = ((n(ind) * ((sintm * sintm) + 1.F)) - 0.5F) * ev;

                        f1(ind) = shatxx / rho;
                        f2(ind) = shatxy / rho;
                        f3(ind) = shatyy / rho;
                    } else {
                        // set some quantities to fixed value for temporarily dry points
                        // as they will be used in finite differences
                        costb(ind) = 1.F;
                        f1(ind) = 0.F;
                        f2(ind) = 0.F;
                    }
                }
            }

            // compute ig energy and biphase through evolution equations (eqs. 15 and 16)
            for (int iy = 1; iy <= c3.myc; ++iy) {
                // first grid point (at west boundary)
                const int indf = kgrpnt(1, iy);

                // specify boundary conditions meant for energy flux balance (eqs. 17-19)
                float deploc = dep2(indf);
                float mu = 1.F - (((w_l * w_l) - (((c3.grav * deploc) * kbly) * kbly)) /
                                  (((c3.grav * deploc) * kblx(indf)) * kblx(indf)));
                const float eta0 = (f1(indf) + (((2.F * f2(indf)) * kbly) / kblx(indf))) /
                                   ((mu * c3.grav) * deploc);
                z(indf) = std::abs(eta0);
                ut(indf) = (cg(indf) * z(indf)) / deploc;
                float fluxb = ((((0.5F * rho) * cgx(indf)) * deploc) * ut(indf)) * ut(indf);

                // determine offshore boundary condition of evolution equation for biphase
                float biph = 0.F;
                float sinbp = 0.F;
                float cosbp = 1.F;

                // sweep through rows in computational domain to update energy flux and biphase
                for (int ix = 2; ix <= c3.mxc; ++ix) {
                    const int ind = kgrpnt(ix, iy);
                    const int indl = kgrpnt(ix - 1, iy);
                    deploc = dep2(ind);

                    if (ind > 1 && deploc > c3.depmin) {
                        // compute cross-shore and alongshore bound infragravity velocities (see
                        // e.g., eq. 9)
                        const float ub = ut(indl) * costb(ind);
                        const float vb = ut(indl) * sintb(ind);

                        // compute work done by the radiation stresses (eq. 14)
                        const float rt = ((0.5F * rho) * (((kblx(ind) * ub) * f1(ind)) +
                                                          ((kbly * vb) * f2(ind)))) *
                                         sinbp;

                        // update infragravity energy flux (eq. 15)
                        fluxb = fluxb + (c3.dx * rt);

                        // update bound infragravity velocity (eq. 12) and surface elevation
                        // (eq. 18)
                        ut(ind) = math::sqrt((2.F * std::abs(fluxb)) / ((rho * cgx(ind)) * deploc));
                        z(ind) = (ut(ind) * deploc) / cg(ind);

                        // compute resonant mismatch (eq. 17)
                        mu = 1.F - (((w_l * w_l) - (((c3.grav * deploc) * kbly) * kbly)) /
                                    (((c3.grav * deploc) * kblx(ind)) * kblx(ind)));

                        // compute contributions to the evolution equation for biphase (eq. 16)
                        const float t1 = -((0.5F * kblx(ind)) * mu);

                        rval = (c3.grav * deploc) * std::abs(z(ind));

                        const float t2 = (0.5F * f1(ind)) / rval;
                        const float t4 = f2(ind) / rval;
                        const float t6 = (0.5F * f3(ind)) / rval;

                        const float f1x = (f1(ind) - f1(indl)) / c3.dx;
                        const float cgdx =
                            ((cg(ind) / costb(ind)) - (cg(indl) / costb(indl))) / c3.dx;
                        const float t3 = ((2.F * f1x) / f1(ind)) - ((costb(ind) * cgdx) / cg(ind));

                        const float f2x = (f2(ind) - f2(indl)) / c3.dx;
                        float t5 = 0.F;
                        if (f2(ind) != 0.F || (f2x != 0.F && kbly != 0.F)) {
                            t5 = ((f2x / f2(ind)) * kbly) / kblx(ind);
                        } else {
                            t5 = 0.F;
                        }

                        const float cphi = ((t1 + (t2 * ((kblx(ind) * cosbp) - (t3 * sinbp)))) +
                                            (t4 * ((kbly * cosbp) - (t5 * sinbp)))) -
                                           (t6 * (((kbly * kbly) / kblx(ind)) * sinbp));

                        // update biphase
                        biph = biph + (c3.dx * cphi);
                        sinbp = math::sin(biph);
                        cosbp = math::cos(biph);
                    } else {
                        // set Ut to zero for temporarily dry points
                        // note: this will be used in finite differences
                        ut(ind) = 0.F;
                    }
                }
            }

            // find appropriate frequency index for storage
            const int jfl = std::abs(fortran::nint(w_l / df));

            for (int iy = 1; iy <= c3.myc; ++iy) {
                // compute bound infragravity variance (eq. 29)
                for (int ix = 1; ix <= c3.mxc; ++ix) {
                    const int ind = kgrpnt(ix, iy);
                    const float deploc = dep2(ind);

                    // find appropriate direction index for storage at each cross-shore location
                    const float idth = (thetab(ind) - hdth) / dth;

                    // FLOOR(NaN) is the largest INTEGER, and adding 1 wraps round
                    int jdl = static_cast<int>(static_cast<unsigned>(fortran::floor(idth)) + 1U);
                    if (jdl < 1) {
                        jdl = jdl + mdc;
                    }

                    // compute fraction of actual directional bin to appropriately assign amount
                    // of bound energy in directional space
                    const float fdb = idth - static_cast<float>(fortran::floor(idth));

                    if (ind > 1 && deploc > c3.depmin) {
                        // EBIG(JDL,JFL,IND) and EBIG(JDL+1,JFL,IND) at the places in EBIG's
                        // storage where SWAN finds them, also for JDL outside 1 to MDC. Where
                        // SWAN adds outside the array, the port does not.
                        const fortran::Index place =
                            (jdl - iem.ebig.lbound(0)) +
                            (((iem.ebig.ubound(0) - iem.ebig.lbound(0)) + 1) *
                             ((jfl - iem.ebig.lbound(1)) +
                              (((iem.ebig.ubound(1) - iem.ebig.lbound(1)) + 1) *
                               (ind - iem.ebig.lbound(2)))));
                        float* const ebig = iem.ebig.data();
                        const float zabs = std::abs(z(ind));
                        // SwanIEM.f90:1200 and 1201: one maxps, 0. the source.
                        if (place >= 0 && place < iem.ebig.size()) {
                            ebig[place] = ebig[place] +
                                          fortran::maxss(((1.F - fdb) * 0.5F) * (zabs * zabs), 0.F);
                        }
                        if (place + 1 >= 0 && place + 1 < iem.ebig.size()) {
                            ebig[place + 1] =
                                ebig[place + 1] + fortran::maxss((fdb * 0.5F) * (zabs * zabs), 0.F);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
