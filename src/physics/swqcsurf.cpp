// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swqcsurf.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/cvmesh.hpp"
#include "grid/swaninterpolatepoint.hpp"
#include "physics/qc_wigner.hpp"
#include "service/cfft2.hpp"

namespace barracuda::swan {

void swqcsurf(model::Modules& m, fortran::Io& io, float* memqcb_, const float* ac2_,
              const float* dep2_, std::complex<double>* cfd_, double* wfd_, const double* wsavd_,
              const float* kwave_, const float* cgo_, const float* spcdir_, const float* spcsig_) {
    auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& o4 = m.ocpcomm4;
    auto& par = m.m_parall;
    const auto& q = m.swanqcm;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int mxd = q.mxd;
    const int myd = q.myd;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<std::complex<double>, 2> cfd(cfd_, {myd, mxd});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<float, 3> memqcb(memqcb_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});

    // bulk dissipation in QC framework, and the Wigner distribution
    fortran::Array<float, 2> disqc({myd, mxd});
    fortran::Array<float, 2> w({myd, mxd});

    static int ient = 0;
    if (o4.ltrace) {
        strace(m, io, ient, "SWQCSURF");
    }

    const int kc = c3.kcgrd(1);

    for (int is = 1; is <= msc; ++is) {
        for (int id = 1; id <= mdc; ++id) {
            memqcb(id, is, kc) = 0.F;
        }
    }

    const float dp = dep2(kc);
    if (!(dp > c3.depmin)) {
        return;
    }

    int ierr = 0;

    // The interpolation weights and the indices of the grid point or
    // frequency and direction below, as SWQCSURF and its internal procedures
    // share them.
    float wi1 = 0.F;
    float wi2 = 0.F;
    float wj1 = 0.F;
    float wj2 = 0.F;
    bool outsid = false;

    // bdiss: the bulk dissipation as a function of spatial lag (see Eq. 16),
    // half of that interpolated at the point offset by half the lag and half
    // at the point offset by minus half the lag.
    // note: this subroutine makes use of geographical grid (regular,
    // curvilinear or unstructured) and associated data
    const auto bdiss = [&]() {
        // broken x- and y-coordinates, and the negative and positive
        // contributions to bulk dissipation
        fortran::Array<float, 1> xc({fortran::Index{mxd} * myd});
        fortran::Array<float, 1> yc({fortran::Index{mxd} * myd});
        fortran::Array<float, 2> dneg({myd, mxd});
        fortran::Array<float, 2> dpos({myd, mxd});

        // One half: dpos at the points offset by plus half the lag, dneg at
        // those offset by minus half of it.
        const auto half = [&](fortran::Array<float, 2>& dhalf, bool minus) {
            const auto offset = [minus](float p, float lag) {
                return minus ? p - 0.5F * lag : p + 0.5F * lag;
            };

            // first, compute broken coordinates for the offset points to be
            // interpolated ...
            if (c2.optg == 1) {
                // regular grid
                const float xp = m.m_genarr.xcgrid(c3.ixcgrd(1), c3.iycgrd(1));
                const float yp = m.m_genarr.ycgrid(c3.ixcgrd(1), c3.iycgrd(1));

                int j = 0;

                for (int ixd = 1; ixd <= mxd; ++ixd) {
                    const float x = offset(xp, q.xpd(ixd));

                    for (int iyd = 1; iyd <= myd; ++iyd) {
                        const float y = offset(yp, q.ypd(iyd));

                        j = j + 1;

                        xc(j) = ((x - c3.xpc) * c3.cospc + (y - c3.ypc) * c3.sinpc) / c3.dx;
                        yc(j) = (-((x - c3.xpc) * c3.sinpc) + (y - c3.ypc) * c3.cospc) / c3.dy;
                    }
                }
            } else if (c2.optg == 3) {
                // curvilinear grid
                const float xp = m.m_genarr.xcgrid(c3.ixcgrd(1), c3.iycgrd(1));
                const float yp = m.m_genarr.ycgrid(c3.ixcgrd(1), c3.iycgrd(1));

                fortran::Fixed<int, 6> itmp{};
                fortran::Fixed<float, 4> rtmp{};
                itmp(1) = c3.mxc;
                itmp(2) = c3.myc;
                itmp(3) = c3.mcgrd;
                itmp(4) = c3.ngrbnd;
                itmp(5) = par.mxf;
                itmp(6) = par.myf;

                rtmp(1) = par.xclmin;
                rtmp(2) = par.xclmax;
                rtmp(3) = par.yclmin;
                rtmp(4) = par.yclmax;

                c3.mxc = par.mxcgl;
                c3.myc = par.mycgl;
                c3.mcgrd = par.mcgrdgl;
                c3.ngrbnd = par.ngrbgl;
                par.mxf = 1;
                par.myf = 1;

                par.xclmin = c3.xcgmin;
                par.xclmax = c3.xcgmax;
                par.yclmin = c3.ycgmin;
                par.yclmax = c3.ycgmax;

                int j = 0;

                for (int ixd = 1; ixd <= mxd; ++ixd) {
                    const float x = offset(xp, q.xpd(ixd));

                    for (int iyd = 1; iyd <= myd; ++iyd) {
                        const float y = offset(yp, q.ypd(iyd));

                        float xcl = 0.F;
                        float ycl = 0.F;
                        cvmesh(m, io, x, y, xcl, ycl, par.kgrpgl.data(), par.xgrdgl.data(),
                               par.ygrdgl.data(), par.kgrbgl.data());

                        j = j + 1;

                        xc(j) = xcl;
                        yc(j) = ycl;
                    }
                }

                c3.mxc = itmp(1);
                c3.myc = itmp(2);
                c3.mcgrd = itmp(3);
                c3.ngrbnd = itmp(4);
                par.mxf = itmp(5);
                par.myf = itmp(6);

                par.xclmin = rtmp(1);
                par.xclmax = rtmp(2);
                par.yclmin = rtmp(3);
                par.yclmax = rtmp(4);
            }

            // ... then carry out the interpolation for the contribution to
            // bulk dissipation
            if (c2.optg != 5) {
                const int mxcgl = par.mxcgl;
                const int mycgl = par.mycgl;

                int j = 0;

                for (int ixd = 1; ixd <= mxd; ++ixd) {
                    for (int iyd = 1; iyd <= myd; ++iyd) {
                        j = j + 1;

                        outsid = false;

                        int ixg = 0;
                        if (xc(j) <= 0.F) {
                            ixg = 1;
                            wi2 = 0.F;
                            if (xc(j) < -0.1F) {
                                outsid = true;
                            }
                        } else if (xc(j) >= static_cast<float>(mxcgl - 1)) {
                            ixg = mxcgl - 1;
                            wi2 = 1.F;
                            if (xc(j) > static_cast<float>(mxcgl) - 0.9F) {
                                outsid = true;
                            }
                        } else {
                            ixg = static_cast<int>(xc(j));
                            wi2 = xc(j) - static_cast<float>(ixg);
                            ixg = ixg + 1;
                        }

                        int iyg = 0;
                        if (yc(j) <= 0.F) {
                            iyg = 1;
                            wj2 = 0.F;
                            if (yc(j) < -0.1F) {
                                outsid = true;
                            }
                        } else if (yc(j) >= static_cast<float>(mycgl - 1)) {
                            iyg = mycgl - 1;
                            wj2 = 1.F;
                            if (yc(j) > static_cast<float>(mycgl) - 0.9F) {
                                outsid = true;
                            }
                        } else {
                            iyg = static_cast<int>(yc(j));
                            wj2 = yc(j) - static_cast<float>(iyg);
                            iyg = iyg + 1;
                        }

                        wi1 = 1.F - wi2;
                        wj1 = 1.F - wj2;

                        if (outsid) {
                            dhalf(iyd, ixd) = 0.F;
                        } else {
                            const auto& kgrpgl = par.kgrpgl;
                            const auto& disbk0 = q.disbk0;
                            dhalf(iyd, ixd) = wi1 * wj1 * disbk0(kgrpgl(ixg, iyg)) +
                                              wi1 * wj2 * disbk0(kgrpgl(ixg, iyg + 1)) +
                                              wi2 * wj1 * disbk0(kgrpgl(ixg + 1, iyg)) +
                                              wi2 * wj2 * disbk0(kgrpgl(ixg + 1, iyg + 1));
                        }
                    }
                }
            } else {
                // unstructured mesh
                const int vs1 = m.swancompdata.vs(1);
                const float xp = m.swangriddata.xcugrd(vs1);
                const float yp = m.swangriddata.ycugrd(vs1);

                for (int ixd = 1; ixd <= mxd; ++ixd) {
                    const float x = offset(xp, q.xpd(ixd));

                    for (int iyd = 1; iyd <= myd; ++iyd) {
                        const float y = offset(yp, q.ypd(iyd));

                        if (x < c3.xcgmin || x > c3.xcgmax || y < c3.ycgmin || y > c3.ycgmax) {
                            dhalf(iyd, ixd) = 0.F;
                        } else {
                            swaninterpolatepoint(m, io, dhalf(iyd, ixd), x, y, q.disbk0.data(),
                                                 0.F);
                        }
                    }
                }
            }
        };

        half(dpos, false);

        // repeat for the negative part of bulk dissipation ...
        half(dneg, true);

        // ... finally, compute the total bulk dissipation
        for (int ixd = 1; ixd <= mxd; ++ixd) {
            for (int iyd = 1; iyd <= myd; ++iyd) {
                disqc(iyd, ixd) = 0.5F * (dpos(iyd, ixd) + dneg(iyd, ixd));
            }
        }
    };

    // SUM(DISQC) or SUM(W), in array element order.
    const auto sum = [&](const fortran::Array<float, 2>& a) {
        float total = 0.F;
        for (int ixd = 1; ixd <= mxd; ++ixd) {
            for (int iyd = 1; iyd <= myd; ++iyd) {
                total = total + a(iyd, ixd);
            }
        }
        return total;
    };

    // interpolate Wigner distribution to the wave number grid associated
    // with the spatial lag grid
    for (int ixd = 1; ixd <= mxd; ++ixd) {
        for (int iyd = 1; iyd <= myd; ++iyd) {
            w(iyd, ixd) =
                qc_wigner(m, q.kxd(ixd), q.kyd(iyd), dp, &ac2(1, 1, kc), spcdir_, spcsig_);
        }
    }

    // compute correlation function by means of the inverse Fourier transform
    // of Wigner distribution
    for (int ixd = 1; ixd <= mxd; ++ixd) {
        for (int iyd = 1; iyd <= myd; ++iyd) {
            cfd(iyd, ixd) = {static_cast<double>(w(iyd, ixd)), 0.0};
        }
    }

    // local bulk dissipation at current grid point (from previous
    // iteration)
    float disbk = 0.F;
    float dkx = 0.F;
    float dky = 0.F;
    float vard = 0.F;
    float varw = 0.F;

    // varchk: scales the dissipation so that its variance is the bulk
    // dissipation's times the Wigner distribution's, after making a positive
    // variance smaller at most twice.
    const auto varchk = [&]() {
        constexpr int maxit = 2;  // maximum number of iterations
        constexpr float larger = 1.01F;  // factor to make matrix element larger
        constexpr float smaller = 0.99F;  // factor to make matrix element smaller

        int j = 0;

        while (vard > 0.F && j < maxit) {  // 10
            j = j + 1;

            for (int ixd = 1; ixd <= mxd; ++ixd) {
                for (int iyd = 1; iyd <= myd; ++iyd) {
                    if (disqc(iyd, ixd) > 0.F) {
                        disqc(iyd, ixd) = smaller * disqc(iyd, ixd);
                    } else if (disqc(iyd, ixd) < 0.F) {
                        disqc(iyd, ixd) = larger * disqc(iyd, ixd);
                    }
                }
            }

            vard = sum(disqc) * dkx * dky;
        }

        if (o4.itest >= 50) {
            if (j > 0) {
                // check convergence
                if (c2.optg != 5) {
                    io.write(o4.prtest, "(a,i2,a,i5,a,i5,a)")
                        << " ++ number of iterations to correct variance of bulk dissipation is "
                        << j << " in grid point (" << c3.ixcgrd(1) + par.mxf - 1 << ","
                        << c3.iycgrd(1) + par.myf - 1 << ")";
                } else {
                    io.write(o4.prtest, "(a,i2,a,i7)")
                        << " ++ number of iterations to correct variance of bulk dissipation is "
                        << j << " in vertex k = " << m.swancompdata.vs(1);
                }
            } else if (disbk < 0.F && varw > 0.F) {
                // otherwise check consistency variance (see Eq. 25)
                if (vard != varw * disbk) {
                    const float rdev =
                        100.F * std::abs(vard - varw * disbk) / std::abs(varw * disbk);
                    if (rdev > 1.F) {
                        if (c2.optg != 5) {
                            io.write(o4.prtest, "(a,f5.1,a,i5,a,i5,a)")
                                << "integral of QC dissipation is not consistent - deviation="
                                << rdev << " % in grid point (" << c3.ixcgrd(1) + par.mxf - 1 << ","
                                << c3.iycgrd(1) + par.myf - 1 << ")";
                        } else {
                            io.write(o4.prtest, "(a,f5.1,a,i7)")
                                << "integral of QC dissipation is not consistent - deviation="
                                << rdev << " % in vertex k = " << m.swancompdata.vs(1);
                        }
                    }
                }
            }
        }

        if (vard < 0.F && varw > 0.F) {
            for (int ixd = 1; ixd <= mxd; ++ixd) {
                for (int iyd = 1; iyd <= myd; ++iyd) {
                    disqc(iyd, ixd) = disqc(iyd, ixd) * varw * disbk / vard;
                }
            }
        } else {
            disqc.fill(0.F);
        }
    };

    cfft2b(io, myd, myd, mxd, cfd_, wsavd_, q.lensvd, wfd_, q.lenwfd, ierr);
    if (ierr == 0) {
        // compute bulk dissipation as function of spatial lag (see Eq. 16)
        bdiss();

        const int ixnyq = mxd / 2 + 1;
        const int iynyq = myd / 2 + 1;

        disbk = disqc(iynyq, ixnyq);  // = disbk0(KCGRD(1))

        // compute the product of bulk dissipation and correlation function
        // (see Eq. 23). The REAL factor is the COMPLEX(KIND=8) (d, 0), and
        // gfortran multiplies in full: (d re - im 0, d im + re 0).
        for (int ixd = 1; ixd <= mxd; ++ixd) {
            int ixs = 0;
            if (ixd < ixnyq) {
                ixs = ixd + ixnyq - 1 + fortran::mod(mxd, 2);
            } else {
                ixs = ixd - ixnyq + 1;
            }

            for (int iyd = 1; iyd <= myd; ++iyd) {
                int iys = 0;
                if (iyd < iynyq) {
                    iys = iyd + iynyq - 1 + fortran::mod(myd, 2);
                } else {
                    iys = iyd - iynyq + 1;
                }

                const auto d = static_cast<double>(disqc(iyd, ixd));
                const double re = cfd(iys, ixs).real();
                const double im = cfd(iys, ixs).imag();
                cfd(iys, ixs) = {(d * re) - (im * 0.0), (d * im) + (re * 0.0)};
            }
        }

        // compute the dissipation term owing to the Fourier transform of the
        // product to the wave number grid (see Eq. 23)
        cfft2f(io, myd, myd, mxd, cfd_, wsavd_, q.lensvd, wfd_, q.lenwfd, ierr);
    }
    if (ierr == 0) {
        // note: the imaginary part of cfd must be zero
        for (int ixd = 1; ixd <= mxd; ++ixd) {
            for (int iyd = 1; iyd <= myd; ++iyd) {
                disqc(iyd, ixd) = static_cast<float>(cfd(iyd, ixd).real());
            }
        }

        // scale dissipation to get the correct variance, which must be
        // negative
        dkx = (q.kxd(mxd) - q.kxd(1)) / static_cast<float>(mxd - 1);
        dky = (q.kyd(myd) - q.kyd(1)) / static_cast<float>(myd - 1);

        vard = sum(disqc) * dkx * dky;
        varw = sum(w) * dkx * dky;

        varchk();

        // transform the dissipation term back to frequency-direction grid
        for (int is = 1; is <= msc; ++is) {
            for (int id = 1; id <= mdc; ++id) {
                // for each frequency and direction compute the corresponding
                // wave number vector ...
                const float kxl = kwave(is, 1) * spcdir(id, 2);
                const float kyl = kwave(is, 1) * spcdir(id, 3);

                // ... and subsequently the corresponding interpolation factors
                const float ikb = (kxl - q.kxd(1)) / dkx;
                const float jkb = (kyl - q.kyd(1)) / dky;

                outsid = false;

                int ik = 0;
                if (ikb < 0.F) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
                    outsid = true;
                } else if (ikb > static_cast<float>(mxd - 1)) {
                    outsid = true;
                } else if (!(ikb != static_cast<float>(mxd - 1))) {
                    ik = mxd - 1;
                    wi2 = 1.F;
                } else {
                    ik = static_cast<int>(ikb);
                    wi2 = ikb - static_cast<float>(ik);
                    ik = ik + 1;
                }

                int jk = 0;
                if (jkb < 0.F) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
                    outsid = true;
                } else if (jkb > static_cast<float>(myd - 1)) {
                    outsid = true;
                } else if (!(jkb != static_cast<float>(myd - 1))) {
                    jk = myd - 1;
                    wj2 = 1.F;
                } else {
                    jk = static_cast<int>(jkb);
                    wj2 = jkb - static_cast<float>(jk);
                    jk = jk + 1;
                }

                float ctb = 0.F;
                if (outsid) {
                    ctb = 0.F;
                } else {
                    wi1 = 1.F - wi2;
                    wj1 = 1.F - wj2;
                    ctb = wi1 * wj1 * disqc(jk, ik) + wi1 * wj2 * disqc(jk + 1, ik) +
                          wi2 * wj1 * disqc(jk, ik + 1) + wi2 * wj2 * disqc(jk + 1, ik + 1);
                }

                // multiply with the inverse of Jacobian
                memqcb(id, is, kc) = ctb * kwave(is, 1) / cgo(is, 1);
            }
        }
    }

    // 10
    if (ierr != 0) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,i6)")
            << "something went wrong with the Fourier transform - return code is " << ierr;
        msgerr(m, io, 4, msgstr.trimmed());
    }
}

}  // namespace barracuda::swan
