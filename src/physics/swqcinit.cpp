// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swqcinit.hpp"

#include <array>
#include <cstddef>
#include <new>
#include <string>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

namespace {

// gfortran's STAT value for a failed ALLOCATE (LIBERROR_ALLOCATION).
constexpr int kAllocationFailure = 5014;

// ALLOCATE (A(n), STAT=ISTAT): the value of ISTAT.
int allocate_stat(fortran::Array<float, 1>& a, int n) {
    try {
        a.allocate({n});
    } catch (const std::bad_alloc&) {
        return kAllocationFailure;
    }
    return 0;
}

// WRITE (MSGSTR, '(A,I6)') text, ISTAT and CALL MSGERR (4, TRIM(MSGSTR)).
void allocation_problem(model::Modules& m, fortran::Io& io, const char* text, int istat) {
    fortran::Character<80> msgstr;
    fortran::write_internal(msgstr.span(), "(a,i6)") << text << istat;
    msgerr(m, io, 4, msgstr.trimmed());
}

}  // namespace

void swqcinit(model::Modules& m, fortran::Io& io, const int* bgridp_, const float* compda_) {
    auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& c4 = m.swcomm4;
    const auto& o4 = m.ocpcomm4;
    const auto& par = m.m_parall;
    const auto& g = m.m_genarr;
    auto& q = m.swanqcm;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const int, 1> bgridp(bgridp_, {fortran::Index{6} * c2.nbgrpt});
    const fortran::ArrayView<const float, 2> compda(compda_, {mcgrd, c3.mcmvar});

    // The local arrays, zero at entry as -finit-local-zero makes them.
    fortran::Array<float, 1> arr({msc});
    fortran::Array<float, 1> cg({msc});
    fortran::Array<float, 1> ebk({msc});
    fortran::Array<float, 1> k({msc});

    // SWAN leaves KXMAX and KYMAX undefined for a directional sector that
    // starts at 0 degrees, which none of the cases below takes. The
    // reference is built with -finit-local-zero, which makes them zero, and
    // so does the port.
    float kxmax = 0.F;
    float kymax = 0.F;

    static int ient = 0;
    if (o4.ltrace) {
        strace(m, io, ient, "SWQCINIT");
    }

    // compute the mean and standard deviation of the incoming spectrum in
    // terms of wave number
    float kmean = -9999.F;
    float sdev = 9999.F;

    // also compute the maximum incident wave height meant for stopping
    // criterion
    float hsi = -9999.F;

    if (c2.nbgrpt > 0) {
        for (int ib = 1; ib <= c2.nbgrpt; ++ib) {
            const int ic = bgridp(6 * ib - 5);

            if (bgridp(6 * ib - 4) == 1) {
                // first, compute moment of zeroth order of incoming spectrum
                float m0 = 0.F;
                for (int is = 1; is <= msc; ++is) {
                    const float fac = g.spcsig(is) * g.spcsig(is);
                    for (int id = 1; id <= mdc; ++id) {
                        m0 = m0 + fac * g.ac2(id, is, ic);
                    }
                }
                m0 = m0 * c3.frintf * c3.ddir;

                if (!(m0 != 0.F)) {
                    continue;
                }

                // compute the significant wave height
                float hi = 0.F;
                if (m0 > 0.F) {
                    hi = 4.F * math::sqrt(m0);
                } else {
                    hi = 0.F;
                }

                // SwanQCM.f90:265: maxss, HSI the source.
                hsi = fortran::maxss(hi, hsi);

                // next, obtain local depth ...
                const float dp = compda(ic, c3.jdp2);

                // ... and subsequently the wave numbers
                kscip1(m, io, msc, g.spcsig.data(), dp, k.data(), cg.data(), arr.data(),
                       arr.data());

                // compute the incoming energy density in wave number space,
                // integrated over all directions
                for (int is = 1; is <= msc; ++is) {
                    ebk(is) = 0.F;
                    for (int id = 1; id <= mdc - 1; ++id) {
                        ebk(is) = ebk(is) + g.ac2(id, is, ic) + g.ac2(id + 1, is, ic);
                    }
                    // the Jacobian is the group velocity
                    ebk(is) = 0.5F * c3.ddir * cg(is) * g.spcsig(is) * ebk(is);
                }

                // compute the mean wave number
                float km = 0.F;
                for (int is = 1; is <= msc - 1; ++is) {
                    km = km + (k(is + 1) - k(is)) * (k(is) * ebk(is) + k(is + 1) * ebk(is + 1));
                }
                km = 0.5F * km / m0;

                // SwanQCM.f90:294: maxss, KM the source, or KMEAN when the loop
                // above is empty (MSC 1), where GCC has a copy of the
                // statement.
                kmean = msc - 1 >= 1 ? fortran::maxss(kmean, km) : fortran::maxss(km, kmean);

                // compute the standard deviation
                float sd = 0.F;
                for (int is = 1; is <= msc - 1; ++is) {
                    const float d1 = k(is) - km;
                    const float d2 = k(is + 1) - km;
                    sd = sd + (k(is + 1) - k(is)) * ((d1 * d1) * ebk(is) + (d2 * d2) * ebk(is + 1));
                }
                sd = math::sqrt(0.5F * sd / m0);

                // SwanQCM.f90:304: minss, SDEV the source.
                sdev = fortran::minss(sd, sdev);

                // test output: parameters in test points on boundary
                if (c4.nptst > 0) {
                    for (int j = 1; j <= c4.nptst; ++j) {
                        int ix = 0;
                        int iy = 0;
                        bool lpb = false;
                        if (c2.optg != 5) {
                            ix = g.xytst(2 * j - 1);
                            iy = g.xytst(2 * j);
                            lpb = ic == g.kgrpnt(ix, iy);
                        } else {
                            ix = g.xytst(j);
                            lpb = ic == ix;
                        }
                        if (lpb) {
                            if (c2.optg != 5) {
                                io.write(o4.prtest, "(' boundary point', 3i8)")
                                    << ib << ix - 1 << iy - 1;
                            } else {
                                io.write(o4.prtest, "(' boundary vertex', 2i8)") << ib << ix;
                            }
                            io.write(o4.prtest,
                                     "(' mean wave number and standard deviation: ', 2e12.4)")
                                << km << sd;
                        }
                    }
                }
            }
        }
    }

    // perform global reductions in parallel run
    swreduce(m, io, &kmean, 1, par.swreal, par.swmax);
    swreduce(m, io, &sdev, 1, par.swreal, par.swmin);
    swreduce(m, io, &hsi, 1, par.swreal, par.swmax);
    if (stpnow(m, io)) {
        return;
    }

    if (sdev != 9999.F) {
        if (o4.itest >= 50) {
            io.write(o4.prtest, "(a,f8.5)")
                << " standard deviation of incoming spectra (1/m) = " << sdev;
        }
    } else {
        msgerr(m, io, 3, "unable to compute standard deviation of incoming spectra");
        msgerr(m, io, 0, "please instead specify resolution of the wave number grid!");
    }

    // redefine absolute stopping criterion by taking into account the scale
    // of incident wave height
    c3.pnums(2) = c3.pnums(2) * hsi;

    // determine size and resolution of the wave number grid
    float kxmin = c3.pscat(3);
    float kymin = c3.pscat(4);
    float kxlen = c3.pscat(5);
    float kylen = c3.pscat(6);

    const float rfac = c3.pscat(7);

    if (!(kxlen != 0.F) && !(kylen != 0.F)) {
        // construct wave number grid based on the frequency-direction grid

        // first, find minimum and maximum depth
        float hmin = 99999.F;
        float hmax = -99999.F;

        for (int ic = 1; ic <= mcgrd; ++ic) {
            const float dp = compda(ic, c3.jdp2);

            if (dp > c3.depmin) {
                // SwanQCM.f90:376 and 377: minss and maxss, DP the source.
                hmin = fortran::minss(hmin, dp);
                hmax = fortran::maxss(hmax, dp);
            }
        }

        // perform global reductions in parallel run
        swreduce(m, io, &hmin, 1, par.swreal, par.swmin);
        swreduce(m, io, &hmax, 1, par.swreal, par.swmax);
        if (stpnow(m, io)) {
            return;
        }

        // next, compute minimum and maximum absolute wave numbers ...
        kscip1(m, io, 1, &g.spcsig(1), hmin, k.data(), cg.data(), arr.data(), arr.data());
        [[maybe_unused]] const float kmin = k(1);

        kscip1(m, io, 1, &g.spcsig(msc), hmax, k.data(), cg.data(), arr.data(), arr.data());
        const float kmax = k(1);

        // finally, determine size and resolution of the intended wave number
        // grid for scattering
        if (c3.fulcir) {
            kxmin = -kmax;
            kxmax = kmax;
            kymin = -kmax;
            kymax = kmax;
        } else {
            const float pi = c3.pi;
            const float pi2 = c3.pi2;
            float dir1 = g.spcdir(1, 1);
            float dir2 = g.spcdir(mdc, 1);

            // normalizes spectral directions to [0,2pi]
            dir1 = dir1 - (static_cast<float>(fortran::floor(dir1 / pi2)) * pi2);
            dir2 = dir2 - (static_cast<float>(fortran::floor(dir2 / pi2)) * pi2);

            if (dir1 > 0.F && !(dir1 > 0.5F * pi)) {
                kxmax = kmax * math::cos(dir1);
                kymax = kmax;

                if (dir2 < pi) {
                    kxmin = -(kmax * math::cos(pi - dir2));
                    kymin = 0.F;
                } else if (dir2 < 1.5F * pi) {
                    kxmin = -kmax;
                    kymin = -(kmax * math::cos(1.5F * pi - dir2));
                } else {
                    // SwanQCM.f90:432: maxss, KXMAX the source.
                    kxmax = fortran::maxss(kmax * math::cos(dir2), kxmax);

                    kxmin = -kmax;
                    kymin = -kmax;
                }
            } else if (dir1 > 0.5F * pi && !(dir1 > pi)) {
                kxmin = -kmax;
                kymax = kmax * math::cos(0.5F * pi - dir1);

                if (dir2 < 1.5F * pi) {
                    kxmax = 0.F;
                    kymin = -(kmax * math::cos(1.5F * pi - dir2));
                } else if (dir2 < pi2) {
                    kxmax = kmax * math::cos(dir2);
                    kymin = -kmax;
                } else {
                    // SwanQCM.f90:456: maxss, KYMAX the source.
                    kymax = fortran::maxss(kmax * math::sin(dir2), kymax);

                    kxmax = kmax;
                    kymin = -kmax;
                }
            } else if (dir1 > pi && !(dir1 > 1.5F * pi)) {
                kxmin = -(kmax * math::cos(pi - dir1));
                kymin = -kmax;

                if (dir2 < pi2) {
                    kxmax = kmax * math::cos(dir2);
                    kymax = 0.F;
                } else if (dir2 < 0.5F * pi) {
                    kxmax = kmax;
                    kymax = kmax * math::sin(dir2);
                } else {
                    // SwanQCM.f90:480: minss, KXMIN the source.
                    kxmin = fortran::minss(-(kmax * math::cos(pi - dir2)), kxmin);

                    kxmax = kmax;
                    kymax = kmax;
                }
            } else if (dir1 > 1.5F * pi && !(dir1 > pi2)) {
                kxmax = kmax;
                kymin = -(kmax * math::cos(1.5F * pi - dir1));

                if (dir2 < 0.5F * pi) {
                    kxmin = 0.F;
                    kymax = kmax * math::sin(dir2);
                } else if (dir2 < pi) {
                    kxmin = -(kmax * math::cos(pi - dir2));
                    kymax = kmax;
                } else {
                    // SwanQCM.f90:504: minss, -KMAX*COS(1.5*PI-DIR2) the source.
                    kymin = fortran::minss(kymin, -(kmax * math::cos(1.5F * pi - dir2)));

                    kxmin = -kmax;
                    kymax = kmax;
                }
            }
        }

        kxlen = kxmax - kxmin;
        kylen = kymax - kymin;
    }

    float dkx = 0.F;
    float dky = 0.F;
    if (q.mkxc == -1 && q.mkyc == -1) {
        dkx = sdev / rfac;
        dky = sdev / rfac;
        q.mkxc = 1 + fortran::nint(kxlen / dkx);
        q.mkyc = 1 + fortran::nint(kylen / dky);
    } else {
        dkx = kxlen / static_cast<float>(q.mkxc);
        dky = kylen / static_cast<float>(q.mkyc);
        q.mkxc = q.mkxc + 1;
        q.mkyc = q.mkyc + 1;
    }
    if (dkx > sdev || dky > sdev) {
        msgerr(m, io, 1, "spectral space too coarse to capture wave interferences properly");
        // SwanQCM.f90:533: maxss, DKY the source.
        io.write(o4.printf, "(' maximum resolvable coherent length scale is ', f9.2,' m')")
            << c3.pi2 / fortran::maxss(dkx, dky);
    }

    // allocate wave number grid for scattering
    int istat = 0;
    if (!q.kx.allocated()) {
        istat = allocate_stat(q.kx, q.mkxc);
    }
    if (istat == 0 && !q.ky.allocated()) {
        istat = allocate_stat(q.ky, q.mkyc);
    }
    if (istat != 0) {
        allocation_problem(m, io, "allocation problem: wave number space and return code is ",
                           istat);
        return;
    }

    // setup the wave number grid
    q.kx(1) = kxmin;
    for (int ikx = 2; ikx <= q.mkxc; ++ikx) {
        q.kx(ikx) = q.kx(ikx - 1) + dkx;
    }

    q.ky(1) = kymin;
    for (int iky = 2; iky <= q.mkyc; ++iky) {
        q.ky(iky) = q.ky(iky - 1) + dky;
    }

    // compute coherent radius
    // SwanQCM.f90:561: maxss, DKY the source.
    const float clen = c3.pi2 / fortran::maxss(dkx, dky);

    if (o4.itest >= 50) {
        io.write(o4.prtest, "(a,f9.2)")
            << " maximum resolvable coherent length scale (m) = " << clen;
    }

    // construct coherent scattering region
    // note: medium variations only affect statistics within a radius clen/2
    // around grid point (see Smit et al, 2015)
    const float alfa = c3.pscat(1);
    const float qmu = c3.pscat(2);

    // QC domain delimited by a multiple of the mean wave number or
    // user-prescribed maximum scattering wave number
    // SwanQCM.f90:572: minss, QMU the source, and maxss, DKY the source.
    float qmax = fortran::minss(alfa * kmean, qmu) / fortran::maxss(dkx, dky);
    if (qmax < 2.F) {
        msgerr(m, io, 1,
               "range of the QC convolution integral too small - set to minimum required range");
        qmax = 2.F;
    }
    // must be even number to execute the QC summation correctly (see routine
    // SWQCSCAT)
    q.ncoz = 2 * fortran::floor(static_cast<float>(fortran::ceiling(qmax)) / 2.F);
    const float dxps = clen / static_cast<float>(q.ncoz) / 2.F;

    if (!q.xpsc.allocated()) {
        q.xpsc.allocate({q.ncoz});
    }

    // coherent zone is shifted with the origin centered
    q.xpsc(1) = -(clen / 4.F);
    for (int j = 2; j <= q.ncoz; ++j) {
        q.xpsc(j) = q.xpsc(j - 1) + dxps;
    }

    if (o4.screen != o4.printf) {
        io.write(o4.printf,
                 "(/' preparing data for quasi-coherent modelling:'/"
                 "' - maximum resolvable coherent length scale = ',f9.2,' m'/"
                 "' - number of Fourier components             = ', i4/"
                 "' -  xmin = ',f9.2,',  xmax = ',f9.2,',  ymin = ',f9.2,',  ymax = ',f9.2,"
                 "' (m)'/"
                 "' - qxmin = ',f9.3,', qxmax = ',f9.3,', qymin = ',f9.3,', qymax = ',f9.3,"
                 "' (rad/m)')")
            << clen << q.ncoz << q.xpsc(1) << q.xpsc(q.ncoz) + dxps << q.xpsc(1)
            << q.xpsc(q.ncoz) + dxps << -(c3.pi / dxps) << c3.pi / dxps << -(c3.pi / dxps)
            << c3.pi / dxps;
        if (par.iammaster && c3.igen == 4) {
            io.write(o4.screen,
                     "(' ... preparing data for quasi-coherent modelling'//"
                     "'     maximum resolvable coherent length scale = ',f9.2,' m'/"
                     "'     number of Fourier components             = ', i4/)")
                << clen << q.ncoz;
        }
    }

    // set up grids for surf breaking
    if (c3.isurf > 0 && c3.igen == 4) {
        const float pi2 = c3.pi2;
        q.mxd = 2 * fortran::floor((kxmin + kxlen) / dkx);
        q.myd = 2 * fortran::floor((kymin + kylen) / dky);

        const float dxd = pi2 / (static_cast<float>(q.mxd) * dkx);
        const float dyd = pi2 / (static_cast<float>(q.myd) * dky);

        // allocate grids
        istat = 0;
        if (!q.xpd.allocated()) {
            istat = allocate_stat(q.xpd, q.mxd + 1);
        }
        if (istat == 0 && !q.ypd.allocated()) {
            istat = allocate_stat(q.ypd, q.myd + 1);
        }
        if (istat == 0 && !q.kxd.allocated()) {
            istat = allocate_stat(q.kxd, q.mxd + 1);
        }
        if (istat == 0 && !q.kyd.allocated()) {
            istat = allocate_stat(q.kyd, q.myd + 1);
        }
        if (istat != 0) {
            allocation_problem(m, io, "allocation problem: surf breaking grids and return code is ",
                               istat);
            return;
        }

        // construct grids (MXD/2 and MYD/2 are integer divisions)
        const int mxd2 = q.mxd / 2;
        const int myd2 = q.myd / 2;
        for (int ixd = 1; ixd <= q.mxd + 1; ++ixd) {
            q.xpd(ixd) = static_cast<float>(ixd - 1 - mxd2) * dxd;
            q.kxd(ixd) = static_cast<float>(ixd - 1 - mxd2) * dkx;
        }

        for (int iyd = 1; iyd <= q.myd + 1; ++iyd) {
            q.ypd(iyd) = static_cast<float>(iyd - 1 - myd2) * dyd;
            q.kyd(iyd) = static_cast<float>(iyd - 1 - myd2) * dky;
        }
    } else {
        q.mxd = 0;
        q.myd = 0;
    }

    q.mxd = q.mxd + 1;
    q.myd = q.myd + 1;

    // allocate and initialize arrays for storing bulk dissipation
    if (c3.isurf > 0 && c3.igen == 4) {
        istat = 0;
        if (!q.disbk0.allocated()) {
            istat = allocate_stat(q.disbk0, par.mcgrdgl);
        }
        if (istat == 0 && !q.disbk1.allocated()) {
            istat = allocate_stat(q.disbk1, mcgrd);
        }
        if (istat != 0) {
            allocation_problem(m, io, "allocation problem: bulk dissipation and return code is ",
                               istat);
            return;
        }

        q.disbk0.fill(0.F);
        q.disbk1.fill(0.F);
    }

    // set size of work arrays for FFT related to scattering ...
    const int n = q.ncoz * q.ncoz;

    // gfortran folds LOG(2.), which is correctly rounded, as the shim's is.
    const float ln2 = math::log(2.F);
    q.lenwft = 2 * n;
    q.lensav = 2 * q.ncoz + static_cast<int>(math::log(static_cast<float>(q.ncoz)) / ln2) + 4;
    q.lensav = 2 * q.lensav;

    // ... and for FFT related to surf breaking
    q.lenwfd = 2 * q.mxd * q.myd;
    q.lensvd = 2 * q.mxd + static_cast<int>(math::log(static_cast<float>(q.mxd)) / ln2) +
               2 * q.myd + static_cast<int>(math::log(static_cast<float>(q.myd)) / ln2) + 8;
}

}  // namespace barracuda::swan
