// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from mod_xnl4v5.f90: the loci of MODULE M_XNLDATA, Q_CMPLOCUS,
// Q_LOCPOS, Q_POLAR2, Q_LOC_W1W3, Q_MODIFY, Q_SYMMETRY, Q_WEIGHT and
// Q_CHKRES.

#include <cmath>
#include <cstddef>
#include <limits>

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/stop.hpp"
#include "mathlib/math.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/serv_xnl4v5.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;

// Whole-array assignment A = B of two arrays of one shape.
void assign(fortran::Array<float, 1>& a, const fortran::Array<float, 1>& b) {
    for (fortran::Index i = 1; i <= a.ubound(); ++i) {
        a(i) = b(i);
    }
}

}  // namespace

void q_cmplocus(model::Modules& m, fortran::Io& io, float& ka, float& kb, float& km, float& kw,
                float& loclen) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;

    q_stack(m, io, "+q_cmplocus");

    // SWAN also sets EPS to ten times the machine accuracy, which nothing
    // reads.
    const int itest = x.iq_test;

    // The configuration.
    x.px = x.k1x - x.k3x;
    x.py = x.k1y - x.k3y;
    x.pmag = math::sqrt((x.px * x.px) + (x.py * x.py));
    x.xang = math::atan2(-x.px, x.py);
    x.pang = math::atan2(x.py, x.px);
    const float k1m = math::sqrt((x.k1x * x.k1x) + (x.k1y * x.k1y));
    const float k3m = math::sqrt((x.k3x * x.k3x) + (x.k3y * x.k3y));
    const float w1 = x_disper(m, k1m, x.q_depth);
    const float w3 = x_disper(m, k3m, x.q_depth);
    x.q = w1 - w3;

    // The direction of P, reversed when q < 0.
    float pcos = 0.F;
    float psin = 0.F;
    if (x.q < 0.F) {
        x.sang = x.pang + (2.F * c.pih);
        pcos = math::cos(x.pang + (2.F * c.pih));
        psin = math::sin(x.pang + (2.F * c.pih));
    } else {
        x.sang = x.pang;
        pcos = math::cos(x.pang);
        psin = math::sin(x.pang);
    }

    if (itest >= 1) {
        io.write(x.luq_tst, "(a,4f11.5)")
            << "Q_CMPLOCUS: k1x/y k3x/y    :" << x.k1x << x.k1y << x.k3x << x.k3y;
        io.write(x.luq_tst, "(a,3f11.5)")
            << "Q_CMPLOCUS: Px Py Pmag     :" << x.px << x.py << x.pmag;
        io.write(x.luq_tst, "(a,3f11.4)") << "Q_CMPLOCUS: Pang Sang Xang :" << x.pang * c.rade
                                          << x.sang * c.rade << x.xang * c.rade;
        io.write(x.luq_tst, "(a,2f11.5)") << "Q_CMPLOCUS: k1m,k3m        :" << k1m << k3m;
        io.write(x.luq_tst, "(a,f11.5)") << "Q_CMPLOCUS: q              :" << x.q;
    }

    // The first solution along the locus, k2 = k3, or the special case
    // q = 0.
    if (std::abs(x.q) < x.eps_q) {
        q_loc_w1w3(x.k1x, x.k1y, x.k3x, x.k3y, x.nlocus0, x.x2_loc.data(), x.y2_loc.data(),
                   x.x4_loc.data(), x.y4_loc.data(), x.s_loc.data());
        x.nlocus1 = x.nlocus0;
        x.ds_loc.fill(x.s_loc(2) - x.s_loc(1));
        ka = 0.F;
        kb = 0.F;
        km = 0.F;
        kw = 0.F;
        x.sang = x.xang;
    } else {
        // The position of the locus in wave number space.
        q_locpos(m, io, ka, kb, km, kw, loclen);
        if (x.iq_err != 0) {
            q_stack(m, io, "-q_cmplocus");
            return;
        }

        // The start and end points of its tracing.
        const float kx_beg = ka * pcos;
        const float ky_beg = ka * psin;
        const float kx_end = kb * pcos;
        const float ky_end = kb * psin;

        // The locus by the polar method of Van Vledder (2000).
        int ierr = 0;
        q_polar2(m, io, ka, kb, kx_beg, ky_beg, kx_end, ky_end, loclen, ierr);

        // A simple test of its area, since 12 June 2003.
        float area1 = 0.F;
        z_polyarea(x.x2_loc.data(), x.y2_loc.data(), x.nlocus1, area1);
        const float area2 = (((2.F * c.pih) * (kb - ka)) * 0.5F) * kw;
        // mod_xnl4v5.f90:2093: maxss, AREA1/AREA2 the source.
        const float ratio = fortran::maxss(area2 / area1, area1 / area2);

        if (x.iq_test >= 2 && ratio > 1.5F) {
            io.write(x.luq_tst, "(a,4i4,2e12.4,4f12.5)")
                << "Q_CMPLOCUS: Area1/2:" << x.ik_k1 << x.ia_k1 << x.ik_k3 << x.ia_k3 << area1
                << area2 << ratio << ka << kb << kw;
            if (x.ik_k1 == 1 && x.ia_k1 == 1 && x.ik_k3 == 8 && x.ia_k3 == 9) {
                for (int iloc = 1; iloc <= x.nlocus1; ++iloc) {
                    io.write(x.luq_prt, "(i4,4f12.5)")
                        << iloc << x.x2_loc(iloc) << x.y2_loc(iloc)
                        << math::sqrt((x.x2_loc(iloc) * x.x2_loc(iloc)) + x.y2_loc(iloc))
                        << math::atan2(x.y2_loc(iloc), x.x2_loc(iloc)) * c.rade;
                }
            }
        }

        if (ratio > 1.5F && k3m / k1m < 100.F) {
            q_error(m, io, "e", "LOCUS", "Severe problem in POLAR2");
            io.write(x.luq_err, "(a)") << "Q_CMPLOCUS: ratio > 1.5";

            if (x.iq_test >= 2) {
                io.write(x.luq_tst, "(2i5)") << x.nlocus1 << 2;
                for (int iloc = 1; iloc <= x.nlocus1; ++iloc) {
                    io.write(x.luq_tst, "(2f12.5)") << x.x2_loc(iloc) << x.y2_loc(iloc);
                }
            }
            q_stack(m, io, "-q_cmplocus");
            return;
        }

        // The k4 locus, a translation of the k2 locus, since 01/10/2001.
        for (int iloc = 1; iloc <= x.nlocus1; ++iloc) {
            x.x4_loc(iloc) = x.x2_loc(iloc) + x.px;
            x.y4_loc(iloc) = x.y2_loc(iloc) + x.py;
        }
    }

    if (x.iq_test >= 2) {
        io.write(x.luq_tst, "(a,4f12.5,i4)")
            << "Q_CMPLOCUS: k1x/y k3x/y nlocus:" << x.k1x << x.k1y << x.k3x << x.k3y << x.nlocus1;
    }

    // The step sizes, Jacobian terms and coupling coefficients along the
    // locus.
    x.s_loc(1) = 0.F;
    float sum = 0.F;
    float dsp = 0.F;

    for (int iloc = 1; iloc <= x.nlocus1; ++iloc) {
        if (std::abs(x.q) < x.eps_q) {
            // Here the sum of DS_LOC differs from S_LOC(NLOCUS1).
            sum = x.s_loc(x.nlocus1);
        } else {
            // The previous and next points on the locus.
            int ip1 = iloc + 1;
            if (ip1 > x.nlocus1) {
                ip1 = 1;
            }
            int im1 = iloc - 1;
            if (im1 < 1) {
                im1 = x.nlocus1;
            }

            const float dxp = x.x2_loc(iloc) - x.x2_loc(ip1);
            const float dyp = x.y2_loc(iloc) - x.y2_loc(ip1);
            const float dxm = x.x2_loc(iloc) - x.x2_loc(im1);
            const float dym = x.y2_loc(iloc) - x.y2_loc(im1);
            dsp = math::sqrt((dxp * dxp) + (dyp * dyp));
            const float dsm = math::sqrt((dxm * dxm) + (dym * dym));
            if (iloc < x.nlocus1) {
                x.s_loc(iloc + 1) = x.s_loc(iloc) + dsp;
            }
            x.ds_loc(iloc) = 0.5F * (dsp + dsm);
            sum = sum + x.ds_loc(iloc);
        }

        x.jac_loc(iloc) =
            x_jacobian(m, x.x2_loc(iloc), x.y2_loc(iloc), x.x4_loc(iloc), x.y4_loc(iloc));

        x.k2x = x.x2_loc(iloc);
        x.k2y = x.y2_loc(iloc);
        x.k4x = x.x4_loc(iloc);
        x.k4y = x.y4_loc(iloc);

        x.cple_loc(iloc) = x_cple(x.k1x, x.k1y, x.k2x, x.k2y, x.k3x, x.k3y, x.k4x, x.k4y, x.iq_cple,
                                  x.q_depth, x.q_grav);
    }

    if (itest >= 2) {
        for (int iloc = 1; iloc <= x.nlocus1; ++iloc) {
            io.write(x.luq_tst, "(a,i4,4f10.5,2e12.5)")
                << "Q_CMPLOCUS: k2x k2y ds s jac cp:" << iloc << x.x2_loc(iloc) << x.y2_loc(iloc)
                << x.ds_loc(iloc) << x.s_loc(iloc) << x.jac_loc(iloc) << x.cple_loc(iloc);
        }
    }
    if (itest >= 1) {
        io.write(x.luq_tst, "(a,2f10.5)")
            << "Q_CMPLOCUS: length of locus:" << sum << x.s_loc(x.nlocus1) + dsp;
    }

    q_stack(m, io, "-q_cmplocus");
}

void q_locpos(model::Modules& m, fortran::Io& io, float& ka, float& kb, float& km, float& kw,
              float& loclen) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;

    // SWAN sets the local test level from IQ_TEST and then to zero, so that
    // only the fourth root search writes test output, to LUQ_TST.
    constexpr int itest = 0;
    constexpr int lutest = 0;

    q_stack(m, io, "+q_locpos");

    const float eps = std::numeric_limits<float>::epsilon();
    constexpr int maxiter = 20;

    const auto locus1 = [&](float k) { return x_locus1(m, k); };
    const auto locus2 = [&](float lambda) { return x_locus2(m, lambda); };
    int ierr = 0;

    // The maximum is at k2 = P.
    const float kpx = -x.px;
    const float kpy = -x.py;
    const float kp = math::sqrt((kpx * kpx) + (kpy * kpy));
    const float zp = x_locus1(m, kp);

    // The points A and B on the locus.
    if (x.iq_disp == 1) {
        // Explicit in deep water.
        const float qs = x.q / c.sqrtg;
        const float qsq = qs * qs;
        if (qs < 0.F) {
            ka = 0.5F * (-qs + math::sqrt((2.0F * x.pmag) - qsq));
            ka = ka * ka;
            kb = (x.pmag + qsq) / (2.F * qs);
            kb = kb * kb;
        } else {
            ka = 0.5F * (-qs + math::sqrt((2.0F * x.pmag) - qsq));
            ka = -(ka * ka);
            kb = (x.pmag - qsq) / (2.F * qs);
            kb = kb * kb;
        }
        // The locus function at A and B, for the test output only.
        [[maybe_unused]] const float za = x_locus1(m, ka);
        [[maybe_unused]] const float zb = x_locus1(m, kb);

        if constexpr (itest >= 1) {
            io.write(x.luq_tst, "(a,6e12.5)")
                << "Q_LOCPOS: q,pmag,ka,kb,za,zb:" << qs << x.pmag << ka << kb << za << zb;
        }
    } else {
        // In finite depth, the zero crossings of the locus function by
        // iteration.
        float kk1 = 0.F;
        float kk2 = 0.F;
        float zz1 = 0.F;
        float zz2 = 0.F;
        float kacc = 0.F;
        int iter = 0;
        if (x.q < 0.F) {
            // The interval around ka.
            kk1 = 0.F;
            kk2 = kp;

            // Ridders' method.
            // mod_xnl4v5.f90:4002: maxss, KK2 the source.
            kacc = (10.F * fortran::maxss(kk1, kk2)) * eps;
            ka = z_root2(io, locus1, kk1, kk2, kacc, lutest, ierr);

            if constexpr (itest >= 2) {
                if (ierr > 0) {
                    io.write(x.luq_tst, "(a,i4)") << "Q_LOCPOS/Z_ROOT2/IERR/1=" << ierr;
                }
            }

            if constexpr (itest >= 1) {
                io.write(x.luq_tst, "(a,4f12.5)")
                    << "Q_LOCPOS: q kk1 kk2 kmin:" << x.q << kk1 << kk2 << ka;
            }

            // The interval around kb, on either side of the zero crossing.
            kk1 = kp;
            kk2 = kp;
            zz1 = zp;
            zz2 = zp;
            iter = 0;

            while (zz1 * zz2 >= 0.F && iter < maxiter) {
                iter = iter + 1;
                kk2 = kk2 * 2.F;
                zz2 = x_locus1(m, kk2);
                if constexpr (itest >= 2) {
                    io.write(x.luq_tst, "(a,i4,3f12.5,2e13.5)")
                        << "Q_LOCPOS iter q kk1/2 zz1/2:" << iter << x.q << kk1 << kk2 << zz1
                        << zz2;
                }
            }

            if (iter >= maxiter) {
                q_error(m, io, "e", "Start kb", "Too many iterations needed");
                q_stack(m, io, "-q_locpos");
                return;
            }

            // mod_xnl4v5.f90:4037: maxss, KK2 the source.
            kacc = (10.F * fortran::maxss(kk1, kk2)) * eps;
            kb = z_root2(io, locus1, kk1, kk2, kacc, lutest, ierr);
            if constexpr (itest >= 2) {
                if (ierr > 0) {
                    io.write(x.luq_tst, "(a,i4)") << "Q_LOCPOS/Z_ROOT2/IERR/2=" << ierr;
                }
            }
        } else {
            // The interval around ka, for q > 0.
            kk1 = 0.F;
            kk2 = -kp;
            zz1 = x_locus1(m, kk1);
            zz2 = x_locus1(m, kk2);
            iter = 0;

            while (zz1 * zz2 >= 0.F && iter < maxiter) {
                iter = iter + 1;
                kk2 = kk2 * 2.F;
                zz2 = x_locus1(m, kk2);
                if constexpr (itest >= 2) {
                    io.write(x.luq_tst, "(a,i4,3f12.5,2e12.5)")
                        << "Q_LOCPOS: iter q kk1/2 zz1/2:" << iter << x.q << kk1 << kk2 << zz1
                        << zz2;
                }
            }

            if (iter >= maxiter) {
                q_error(m, io, "e", "Start ka", "Too many iterations needed");
                q_stack(m, io, "-q_locpos");
                return;
            }

            // mod_xnl4v5.f90:4071: maxss, ABS(KK1) the source.
            kacc = (10.F * fortran::maxss(std::abs(kk2), std::abs(kk1))) * eps;
            ka = z_root2(io, locus1, kk1, kk2, kacc, lutest, ierr);
            if constexpr (itest >= 2) {
                if (ierr > 0) {
                    io.write(x.luq_tst, "(a,i4)") << "Q_LOCPOS/Z_ROOT2/IERR/3=" << ierr;
                }
            }

            // The interval around kb.
            kk1 = 0.F;
            kk2 = kp;
            zz1 = x_locus1(m, kk1);
            zz2 = x_locus1(m, kk2);
            iter = 0;

            while (zz1 * zz2 >= 0.F && iter < maxiter) {
                iter = iter + 1;
                kk2 = kk2 * 2.F;
                zz2 = x_locus1(m, kk2);
                if constexpr (itest >= 2) {
                    io.write(x.luq_tst, "(a,i4,3f12.5,2e12.5)")
                        << "Q_LOCPOS: iter q kk1/2 zz1/2:" << iter << x.q << kk1 << kk2 << zz1
                        << zz2;
                }
            }

            if (iter >= maxiter) {
                q_error(m, io, "e", "Start kb", "Too many iterations needed");
                q_stack(m, io, "-q_locpos");
                return;
            }

            // mod_xnl4v5.f90:4100: maxss, KK1 the source.
            kacc = (10.F * fortran::maxss(kk2, kk1)) * eps;
            kb = z_root2(io, locus1, kk1, kk2, kacc, x.luq_tst, ierr);
            if constexpr (itest >= 2) {
                if (ierr > 0) {
                    io.write(x.luq_tst, "(a,i4)") << "Q_LOCPOS/Z_ROOT2/IERR/4=" << ierr;
                }
            }
        }

        [[maybe_unused]] const float za = x_locus1(m, ka);
        [[maybe_unused]] const float zb = x_locus1(m, kb);

        if constexpr (itest >= 1) {
            io.write(x.luq_tst, "(a,6e12.5)")
                << "Q_LOCPOS: q,pmag,ka,kb,za,zb:" << x.q << x.pmag << ka << kb << za << zb;
        }
    }

    // The mid point.
    x.kmid = 0.5F * (ka + kb);
    km = x.kmid;

    if (x.q < 0.F) {
        x.kmidx = x.kmid * math::cos(x.pang + (2.F * c.pih));
        x.kmidy = x.kmid * math::sin(x.pang + (2.F * c.pih));
    } else {
        x.kmidx = x.kmid * math::cos(x.pang);
        x.kmidy = x.kmid * math::sin(x.pang);
    }

    if constexpr (itest >= 1) {
        io.write(x.luq_tst, "(a,3f12.6)")
            << "Q_LOCPOS: kmid,kmidx,kmidy:" << x.kmid << x.kmidx << x.kmidy;
    }

    // The width of the locus near its mid point: start values around the
    // crossing point.
    const float beta1 = 0.F;
    const float kk1x = x.kmidx;
    const float kk1y = x.kmidy;
    float beta2 = 0.5F;
    float kk2x = x.kmidx - (beta2 * x.py);
    float kk2y = x.kmidy + (beta2 * x.px);
    float zz1 = x_flocus(m, kk1x, kk1y);
    float zz2 = x_flocus(m, kk2x, kk2y);

    if constexpr (itest >= 1) {
        io.write(x.luq_tst, "(a,4f10.5,2e12.5)")
            << "Q_LOCPOS: k1 k2 z1/2:" << kk1x << kk1y << kk2x << kk2y << zz1 << zz2;
    }

    int iter = 0;
    while (zz1 * zz2 > 0.F && iter < maxiter) {
        iter = iter + 1;
        kk2x = x.kmidx - (beta2 * x.py);
        kk2y = x.kmidy + (beta2 * x.px);
        zz1 = x_flocus(m, kk1x, kk1y);
        zz2 = x_flocus(m, kk2x, kk2y);
        if constexpr (itest >= 1) {
            io.write(x.luq_tst, "(a,i4,4f12.5,2e12.5)")
                << "Q_LOCPOS: iter beta1/2 kk2x/y zz1/2:" << iter << beta1 << beta2 << kk2x << kk2y
                << zz1 << zz2;
        }
        beta2 = beta2 * 2.F;
    }

    // The zero crossing by Ridders' method.
    if constexpr (itest >= 1) {
        io.write(x.luq_tst, "(a,2f10.4,2e13.5)")
            << "Q_LOCPOS: beta1/2 xlocus2(beta1/2):" << beta1 << beta2 << x_locus2(m, beta1)
            << x_locus2(m, beta2);
    }

    // mod_xnl4v5.f90:4165: maxss, BETA1 the source.
    const float bacc = (10.F * fortran::maxss(beta2, beta1)) * eps;
    const float betaw = z_root2(io, locus2, beta1, beta2, bacc, lutest, ierr);

    if (ierr > 0) {
        if constexpr (itest >= 2) {
            io.write(x.luq_tst, "(a,i4)") << "Q_LOCPOS/Z_ROOT2/IERR_W/5=" << ierr;
        }
        q_error(m, io, "e", "ROOT2", "beta");
        q_stack(m, io, "-q_locpos");
        return;
    }

    const float kwx = x.kmidx - (betaw * x.py);
    const float kwy = x.kmidy + (betaw * x.px);
    [[maybe_unused]] const float zw = x_flocus(m, kwx, kwy);
    kw = betaw * x.pmag;

    if constexpr (itest >= 1) {
        io.write(x.luq_tst, "(a,4f12.6,e12.5)")
            << "Q_LOCPOS: betaw kwx kwy kw zw:" << betaw << kwx << kwy << kw << zw;
    }

    // The circumference of the locus, estimated as that of an ellipse,
    // which seems a rather good estimate.
    const float aa = 0.5F * std::abs(ka - kb);
    const float bb = kw;

    float mm = 0.F;
    if (aa > bb) {
        const float r = bb / aa;
        mm = 1.F - (r * r);
    } else {
        const float r = aa / bb;
        mm = 1.F - (r * r);
    }

    const float mm1 = 1.F - mm;
    const float a1 = 0.4630151F;
    const float a2 = 0.1077812F;
    const float b1 = 0.2452727F;
    const float b2 = 0.0412496F;

    // mod_xnl4v5.f90:4199, computed once for 4201: maxss, BB the source.
    if (mm1 == 0.F) {
        loclen = 4.F * fortran::maxss(aa, bb);
    } else {
        loclen = (4.F * fortran::maxss(aa, bb)) *
                 (((1.F + (a1 * mm1)) + (a2 * (mm1 * mm1))) +
                  (((b1 * mm1) + (b2 * (mm1 * mm1))) * math::log(1.F / mm1)));
    }

    if constexpr (itest >= 1) {
        io.write(x.luq_tst, "(a,4f10.5)") << "Q_LOCPOS: aa,bb,mm,mm1:" << aa << bb << mm << mm1;
        io.write(x.luq_tst, "(a,4f10.5)") << "Q_LOCPOS: length of ellipse:" << loclen;
    }

    q_stack(m, io, "-q_locpos");
}

void q_polar2(model::Modules& m, fortran::Io& io, float kmin, float kmax, float /*kx_beg*/,
              float /*ky_beg*/, float /*kx_end*/, float /*ky_end*/, float loclen, int& ierr) {
    auto& x = m.m_xnldata;

    q_stack(m, io, "+q_polar2");

    // The first estimate of the number of k-values along the symmetry axis,
    // and its maximum.
    ierr = 0;
    int npol = ((x.nlocus0 + 1) / 2) + 1;
    const int mpol = x.mlocus / 2;
    // The steps that the test output reads; -finit-local-zero starts them
    // at zero.
    float dk = 0.F;
    float kratio = 0.F;

    switch (x.iq_locus) {
        case 1: {
            // A linear spacing of the wave numbers along the symmetry axis.
            dk = (kmax - kmin) / static_cast<float>(npol - 1);
            for (int ipol = 1; ipol <= npol; ++ipol) {
                x.k_pol(ipol) = kmin + (static_cast<float>(ipol - 1) * dk);
                x.c_pol(ipol) = x_cosk(m, x.k_pol(ipol));
            }
            break;
        }
        case 2: {
            // A variable k-step along the symmetry axis, so that the step
            // along the locus is about constant. The first point:
            int ipol = 1;
            x.k_pol(ipol) = kmin;
            x.c_pol(ipol) = -1.F;
            float kold = kmin;
            float cosold = -1.F;

            // The initial step of the polar wave number.
            x.dk0 = (kmax - kmin) / static_cast<float>(npol);
            const float dsz = loclen / static_cast<float>(x.nlocus0);
            const int npass = 3;
            x.dk0 = x.dk0 / 2.F;
            dk = x.dk0;
            int iend = 0;
            // -finit-local-zero starts DKE at zero; it keeps its value when
            // a step has no length.
            float dke = 0.F;
            float dkold = 0.F;
            float knew = 0.F;
            float cosnew = 0.F;

            if (x.iq_test >= 2) {
                io.write(x.luq_tst, "(a,3f12.6)")
                    << "Q_POLAR2: loclen dsz dk:" << loclen << dsz << dk;
            }

            while (x.k_pol(ipol) < kmax && iend == 0 && ipol < mpol) {
                for (int ipass = 1; ipass <= npass; ++ipass) {
                    // mod_xnl4v5.f90:5441: minss, KMAX the source.
                    knew = fortran::minss(x.k_pol(ipol) + dk, kmax);
                    dkold = knew - x.k_pol(ipol);
                    cosnew = x_cosk(m, knew);
                    const float ang1 = x.pang + math::acos(cosold);
                    const float ang2 = x.pang + math::acos(cosnew);
                    const float kk1 = kold;
                    const float kk2 = knew;
                    const float arg = ((kk1 * kk1) + (kk2 * kk2)) -
                                      (((2.F * kk1) * kk2) * math::cos(ang1 - ang2));
                    const float dsnew = math::sqrt(std::abs(arg));
                    if (dsnew > 0.F) {
                        dke = (dk * dsz) / dsnew;
                    }
                    dk = dke;
                }

                // The new estimate.
                ipol = ipol + 1;
                x.k_pol(ipol) = x.k_pol(ipol - 1) + dkold;
                x.c_pol(ipol) = cosnew;
                kold = knew;
                cosold = cosnew;
                if (std::abs(dkold) < 0.0005F * (kmax - kmin)) {
                    iend = 1;
                }
            }

            // The end point in the last bin.
            if (x.k_pol(ipol) < kmax && ipol < mpol) {
                ipol = ipol + 1;
                x.c_pol(ipol) = -1.F;
                x.k_pol(ipol) = kmax;
            }

            // The number of k-points on the symmetry axis.
            npol = ipol;
            break;
        }
        case 3: {
            // A geometric spacing of the wave numbers along the symmetry axis.
            kratio = math::pow(kmax / kmin, 1.F / (static_cast<float>(npol) - 1.F));
            if (x.iq_test >= 2) {
                io.write(x.luq_tst, "(a,i4,3f11.6)")
                    << "Q_POLAR2: npol kmin kmax kratio:" << npol << kmin << kmax << kratio;
            }
            for (int ipol = 1; ipol <= npol; ++ipol) {
                x.k_pol(ipol) = kmin * math::pow(kratio, static_cast<float>(ipol) - 1.F);
                x.c_pol(ipol) = x_cosk(m, x.k_pol(ipol));
            }
            break;
        }
        default:
            break;
    }

    // The number of points on the locus, always even: the second half is
    // the mirror image of the first.
    x.nlocus1 = (2 * npol) - 2;

    x.a_pol(1) = x.pang + math::acos(x.c_pol(1));
    x.c_pol(1) = math::cos(x.a_pol(1));

    for (int ipol = 2; ipol <= npol; ++ipol) {
        const int jpol = (2 * npol) - ipol;
        x.a_pol(ipol) = x.pang + math::acos(x.c_pol(ipol));
        x.a_pol(jpol) = x.pang - math::acos(x.c_pol(ipol));
        x.c_pol(jpol) = math::cos(x.a_pol(jpol));
        x.k_pol(jpol) = x.k_pol(ipol);
    }

    // The x- and y-positions along the locus.
    for (int ipol = 1; ipol <= x.nlocus1; ++ipol) {
        x.x2_loc(ipol) = x.k_pol(ipol) * math::cos(x.a_pol(ipol));
        x.y2_loc(ipol) = x.k_pol(ipol) * math::sin(x.a_pol(ipol));
    }

    if (x.iq_test >= 1) {
        io.write(x.luq_tst, "(a,3i4)")
            << "Q_POLAR2: nlocus0 npol nlocus1:" << x.nlocus0 << npol << x.nlocus1;
        io.write(x.luq_tst, "(a,2f12.6,i4)")
            << "Q_POLAR2: kmin kmax iq_locus  :" << kmin << kmax << x.iq_locus;
        if (x.iq_locus == 1) {
            io.write(x.luq_tst, "(a,f10.4)") << "Q_POLAR2: dk                  :" << dk;
        }
        if (x.iq_locus == 3) {
            io.write(x.luq_tst, "(a,f10.4)") << "Q_POLAR2: kratio              :" << kratio;
        }
        for (int ipol = 1; ipol <= x.nlocus1; ++ipol) {
            io.write(x.luq_tst, "(a,i4,4f13.7)")
                << "Q_POLAR2: i k(i) a(i) x(i) y(i):" << ipol << x.k_pol(ipol) << x.a_pol(ipol)
                << x.x2_loc(ipol) << x.y2_loc(ipol);
        }
    }

    q_stack(m, io, "-q_polar2");
}

void q_loc_w1w3(float k1x, float k1y, float k3x, float k3y, int npts, float* k2x_, float* k2y_,
                float* k4x_, float* k4y_, float* s_) {
    const ArrayView<float, 1> k2x(k2x_, {npts});
    const ArrayView<float, 1> k2y(k2y_, {npts});
    const ArrayView<float, 1> k4x(k4x_, {npts});
    const ArrayView<float, 1> k4y(k4y_, {npts});
    const ArrayView<float, 1> s(s_, {npts});

    // DIRS rotates the x-axis to the bisecting angle.
    const float dir1 = math::atan2(k1y, k1x);
    const float dir3 = math::atan2(k3y, k3x);
    float dirs = 0.5F * (180.F - std::abs(180.F - std::abs(dir3 - dir1)));
    const float k1m = math::sqrt((k1x * k1x) + (k1y * k1y));

    // The length of k1 in the rotated coordinates.
    const float xk0 = k1m * math::cos(dirs);
    const float yk0 = k1m * math::sin(dirs);

    // The step along the locus, a test value since 11/6/2003.
    const float dk0 = 3.01F / (static_cast<float>(npts) - 1.F);

    dirs = dirs + dir1;

    // Parallel lines on both sides of the origin, rotated over DIRS.
    for (int ipt = 1; ipt <= npts; ++ipt) {
        // NOLINTNEXTLINE(bugprone-integer-division): SWAN's NPTS/2
        const float w2 = (2.F * static_cast<float>(ipt - (npts / 2))) * dk0;
        const float xx2 = w2 * xk0;
        const float yy2 = yk0;
        k2x(ipt) = (xx2 * math::cos(dirs)) - (yy2 * math::sin(dirs));
        k2y(ipt) = (yy2 * math::cos(dirs)) + (xx2 * math::sin(dirs));
        const float xx4 = xx2;
        const float yy4 = -yy2;
        k4x(ipt) = (xx4 * math::cos(dirs)) - (yy4 * math::sin(dirs));
        k4y(ipt) = (yy4 * math::cos(dirs)) + (xx4 * math::sin(dirs));
        s(ipt) = (static_cast<float>(ipt - 1) * dk0) * xk0;
    }
}

void q_modify(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;
    // The old and new coordinates along the locus.
    fortran::Array<float, 1> sold;
    fortran::Array<float, 1> snew;

    q_stack(m, io, "+q_modify");

    const float zero = 0.F;
    const float q_eps = 1.e-5F;
    const int itest = x.iq_test;
    const int tst = x.luq_tst;
    int nold = 0;

    if (itest >= 1) {
        io.write(tst, "(a,i4)") << "Q_MODIFY: iq_mod   :" << x.iq_mod;
        io.write(tst, "(a,i4)") << "Q_MODIFY: iq_xdia  :" << x.iq_xdia;
        io.write(tst, "(a,i4)") << "Q_MODIFY: iq_lump  :" << x.iq_lump;
        io.write(tst, "(a,i4)") << "Q_MODIFY: iq_gauleg:" << x.iq_gauleg;
        io.write(tst, "(a,i4)") << "Q_MODIFY: iq_nsimp :" << x.iq_nsimp;
    }

    // The statements after label 9999.
    const auto finish = [&] { q_stack(m, io, "-q_modify"); };

    if (x.iq_mod == 0) {
        // The points as computed.
        x.nlocus = x.nlocus1;
        assign(x.x2_mod, x.x2_loc);
        assign(x.y2_mod, x.y2_loc);
        assign(x.x4_mod, x.x4_loc);
        assign(x.y4_mod, x.y4_loc);
        assign(x.s_mod, x.s_loc);
        assign(x.ds_mod, x.ds_loc);
        assign(x.jac_mod, x.jac_loc);
        assign(x.cple_mod, x.cple_loc);
        q_symmetry(m, io, x.k1x, x.k1y, x.k3x, x.k3y, x.x4_mod.data(), x.y4_mod.data(),
                   x.sym_mod.data(), x.nlocus);
    } else {
        // A new spacing along the locus. A normal locus is closed by one
        // point more, equal to the first.
        nold = x.nlocus1;

        if (std::abs(x.q) > q_eps) {
            nold = nold + 1;
        }

        // The new number of points.
        int nnew = 0;
        if (x.iq_gauleg > 0) {
            nnew = x.iq_gauleg;
        } else if (x.iq_nsimp > 0) {
            nnew = x.iq_nsimp;
        } else if (x.iq_lump > 0) {
            nnew = x.iq_lump;
        } else {
            nnew = x.nlocus0;
        }

        if (itest >= 1) {
            io.write(tst, "(a,2i4)") << "Q_MODIFY nold nnew:" << x.nlocus1 << nnew;
        }

        sold.allocate({nold});
        snew.allocate({nnew});

        // The length of the locus, open or closed.
        float slen = 0.F;
        if (std::abs(x.q) < q_eps) {
            slen = x.s_loc(nold);
            // SOLD = S_LOC reallocates SOLD to the shape of S_LOC.
            sold.allocate({x.s_loc.ubound()});
            assign(sold, x.s_loc);
        } else {
            // Up to the last point but one, as the locus is closed.
            slen = 0.F;
            for (int iold = 1; iold <= nold - 1; ++iold) {
                sold(iold) = x.s_loc(iold);
                slen = slen + x.ds_loc(iold);
            }

            // Close the locus with the first point.
            sold(nold) = slen;
            x.x2_loc(nold) = x.x2_loc(1);
            x.y2_loc(nold) = x.y2_loc(1);
            x.x4_loc(nold) = x.x4_loc(1);
            x.y4_loc(nold) = x.y4_loc(1);
            x.jac_loc(nold) = x.jac_loc(1);
            x.cple_loc(nold) = x.cple_loc(1);
        }

        // The new spacing and coordinates along the locus.
        if (x.iq_gauleg > 0 && x.iq_qrule == 3) {
            // Gauss-Legendre integration.
            if (x.iq_gauleg > nnew) {
                throw fortran::Stop("Q_MODIFY: iq_gauleg > nlocus0");
            }
            nnew = x.iq_gauleg;
            y_gauleg(zero, slen, snew.data(), x.ds_mod.data(), nnew);

            if (itest >= 1) {
                io.write(tst, "(a,2f10.4,i4)")
                    << "Q_MODIFY: GAULEG x1,x2,n:" << zero << slen << nnew;
                io.write(tst, "(a)") << "Q_MODIFY: Gauss-Legendre spacing";
                {
                    auto write = io.write(tst, "(10f12.4)");
                    for (int inew = 1; inew <= nnew; ++inew) {
                        write << snew(inew);
                    }
                }
                io.write(tst, "(a)") << "Q_MODIFY: Gauss-Legendre weights";
                auto write = io.write(tst, "(10f12.4)");
                for (int inew = 1; inew <= nnew; ++inew) {
                    write << x.ds_mod(inew);
                }
            }
        } else if (x.iq_nsimp > 9 && x.iq_qrule == 2) {
            // Simpson's rule.
            if (x.iq_nsimp > nnew) {
                throw fortran::Stop("Q_MODIFY: iq_nsimp > nlocus0 or < 10");
            }
            nnew = x.iq_nsimp;
            const float dsnew = slen / static_cast<float>(nnew);
            for (int inew = 1; inew <= nnew; ++inew) {
                snew(inew) = (static_cast<float>(inew) - 1.F) * dsnew;
                x.ds_mod(inew) =
                    (dsnew / 3.F) * (2.F + (2.F * static_cast<float>(fortran::mod(inew + 1, 2))));
            }

            if (itest >= 1) {
                io.write(tst, "(a,f10.4,i4,f10.4)")
                    << "Q_MODIFY: NSIMP slen nnew dsnew:" << slen << nnew << dsnew;
                io.write(tst, "(a)") << "Q_MODIFY: Simpson rule, snew:";
                {
                    auto write = io.write(tst, "(10f12.4)");
                    for (int inew = 1; inew <= nnew; ++inew) {
                        write << snew(inew);
                    }
                }
                io.write(tst, "(a)") << "Q_MODIFY: Simpson rule, ds_mod:";
                auto write = io.write(tst, "(10f12.4)");
                for (int inew = 1; inew <= nnew; ++inew) {
                    write << x.ds_mod(inew);
                }
            }
        } else {
            float dsnew = 0.F;
            if (std::abs(x.q) > q_eps) {
                dsnew = slen / static_cast<float>(nnew);
                for (int inew = 1; inew <= nnew; ++inew) {
                    snew(inew) = (static_cast<float>(inew) - 1.F) * dsnew;
                }
            } else {
                dsnew = slen / (static_cast<float>(nnew) - 1.F);
                for (int inew = 1; inew <= nnew; ++inew) {
                    snew(inew) = static_cast<float>(inew - 1) * dsnew;
                }
            }
            x.ds_mod.fill(dsnew);
        }

        if (itest >= 1) {
            io.write(tst, "(a,2f12.5)") << "Q_MODIFY: Slen q:" << slen << x.q;
            io.write(tst, "(a,i4)") << "Q_MODIFY: nold /sold:" << nold;
            {
                auto write = io.write(tst, "(10f12.6)");
                for (fortran::Index i = 1; i <= sold.ubound(); ++i) {
                    write << sold(i);
                }
            }
            io.write(tst, "(a,i4)") << "Q_MODIFY: nnew /snew:" << nnew;
            {
                auto write = io.write(tst, "(10f12.6)");
                for (fortran::Index i = 1; i <= snew.ubound(); ++i) {
                    write << snew(i);
                }
            }
            io.write(tst, "(a)") << "Q_MODIFY: x2_loc";
            {
                auto write = io.write(tst, "(10f13.5)");
                for (int iloc = 1; iloc <= nold; ++iloc) {
                    write << x.x2_loc(iloc);
                }
            }
            io.write(tst, "(a)") << "Q_MODIFY: y2_loc";
            auto write = io.write(tst, "(10f13.5)");
            for (int iloc = 1; iloc <= nold; ++iloc) {
                write << x.y2_loc(iloc);
            }
        }

        int jerr = 0;
        int ierr = 0;
        // Z_INTP1 of an array along the locus, with its message.
        const auto interpolate = [&](const fortran::Array<float, 1>& from,
                                     fortran::Array<float, 1>& to, const char* message) {
            z_intp1(io, sold.data(), from.data(), snew.data(), to.data(), nold, nnew, ierr);
            if (ierr > 0) {
                io.write(x.luq_err, "*") << message << ierr;
            }
            jerr = jerr + ierr;
        };

        if (std::abs(x.q) < 1.e-5F) {
            // The special case q = 0.
            interpolate(x.x2_loc, x.x2_mod, "Z_INTP1 x_loc, ierr=");
            interpolate(x.y2_loc, x.y2_mod, "Z_INTP1 x_loc, ierr=");
            interpolate(x.x4_loc, x.x4_mod, "Z_INTP1 x_loc, ierr=");
            interpolate(x.y4_loc, x.y4_mod, "Z_INTP1 x_loc, ierr=");
            interpolate(x.s_loc, x.s_mod, "Z_INTP1 x_loc, ierr=");

            q_symmetry(m, io, x.k1x, x.k1y, x.k3x, x.k3y, x.x4_mod.data(), x.y4_mod.data(),
                       x.sym_mod.data(), nnew);

            if (x.iq_lump > 0) {
                // Lumping along the locus.
                const float diold = slen / static_cast<float>(nold);
                const float dinew = slen / static_cast<float>(nnew);
                x.ds_mod.fill(0.F);
                q_symmetry(m, io, x.k1x, x.k1y, x.k3x, x.k3y, x.x4_loc.data(), x.y4_loc.data(),
                           x.sym_loc.data(), nold);

                for (int iloc = 1; iloc <= x.nlocus1; ++iloc) {
                    const int jloc =
                        fortran::floor(((static_cast<float>(iloc) - 1.F) * diold) / dinew) + 1;
                    x.ds_mod(jloc) =
                        x.ds_mod(jloc) +
                        (((x.cple_loc(iloc) * x.ds_loc(iloc)) / x.jac_loc(iloc)) * x.sym_loc(iloc));
                    if (itest >= 1) {
                        io.write(tst, "(a,2i4,f8.3,3e12.4,f4.0,e12.4)")
                            << "Q_MODIFY Q=0  iloc,jloc s jac cple ds sym ds_mod:" << iloc << jloc
                            << x.s_loc(iloc) << x.jac_loc(iloc) << x.cple_loc(iloc)
                            << x.ds_loc(iloc) << x.sym_loc(iloc) << x.ds_mod(jloc);
                    }
                    x.jac_mod(jloc) = 1.F;
                    x.cple_mod(jloc) = 1.F;
                }

                // The lumping took the symmetry into account.
                x.sym_mod.fill(1.F);
            } else {
                interpolate(x.jac_loc, x.jac_mod, "Z_INTP1 jac_loc, ierr=");
                interpolate(x.cple_loc, x.cple_mod, "Z_INTP1 cp_loc, ierr=");
            }
        } else {
            // A closed locus.
            interpolate(x.x2_loc, x.x2_mod, "Z_INTP1 x_loc, ierr=");
            interpolate(x.y2_loc, x.y2_mod, "Z_INTP1 y_loc, ierr=");
            interpolate(x.x4_loc, x.x4_mod, "Z_INTP1 x_loc, ierr=");
            interpolate(x.y4_loc, x.y4_mod, "Z_INTP1 y_loc, ierr=");
            interpolate(x.s_loc, x.s_mod, "Z_INTP1 s_loc, ierr=");

            if (itest >= 1) {
                io.write(tst, "(a)") << "Q_MODIFY: s_loc";
                {
                    auto write = io.write(tst, "(10f13.5)");
                    for (int iloc = 1; iloc <= nold; ++iloc) {
                        write << x.s_loc(iloc);
                    }
                }
                io.write(tst, "(a)") << "Q_MODIFY: s_mod";
                auto write = io.write(tst, "(10f13.5)");
                for (int iloc = 1; iloc <= nold; ++iloc) {
                    write << x.s_mod(iloc);
                }
            }

            q_symmetry(m, io, x.k1x, x.k1y, x.k3x, x.k3y, x.x4_mod.data(), x.y4_mod.data(),
                       x.sym_mod.data(), nnew);

            if (x.iq_lump > 0) {
                // Lumping along the locus.
                const float diold = slen / static_cast<float>(nold - 1);
                const float dinew = slen / static_cast<float>(nnew);
                x.ds_mod.fill(0.F);
                q_symmetry(m, io, x.k1x, x.k1y, x.k3x, x.k3y, x.x4_loc.data(), x.y4_loc.data(),
                           x.sym_loc.data(), nold);

                for (int iloc = 1; iloc <= nold - 1; ++iloc) {
                    int jloc = fortran::floor((((static_cast<float>(iloc) - 1.F) * diold) / dinew) +
                                              1.49999F);
                    jloc = fortran::mod((jloc - 1) + nnew, nnew) + 1;
                    x.ds_mod(jloc) =
                        x.ds_mod(jloc) +
                        (((x.cple_loc(iloc) * x.ds_loc(iloc)) / x.jac_loc(iloc)) * x.sym_loc(iloc));
                    if (itest >= 1) {
                        io.write(tst, "(a,2i4,f8.3,3e12.4,f4.0,e12.4)")
                            << "Q_MODIFY: q>0: iloc,jloc, s jac cple ds sym ds_mod:" << iloc << jloc
                            << x.s_loc(iloc) << x.jac_loc(iloc) << x.cple_loc(iloc)
                            << x.ds_loc(iloc) << x.sym_loc(iloc) << x.ds_mod(jloc);
                    }
                    x.jac_mod(jloc) = 1.F;
                    x.cple_mod(jloc) = 1.F;
                }

                // The lumping took the symmetry into account.
                x.sym_mod.fill(1.F);
            } else {
                interpolate(x.jac_loc, x.jac_mod, "Z_INTP1 jac_loc, ierr=");
                interpolate(x.cple_loc, x.cple_mod, "Z_INTP1 cp_loc, ierr=");
            }

            if (jerr > 0) {
                x.iq_err = x.iq_err + 1;
                q_error(m, io, "e", "INTER", "Problem in interpolation process");
                finish();
                return;
            }
        }

        x.nlocus = nnew;
    }

    if (itest >= 1) {
        const auto write_mod = [&](const char* title, const fortran::Array<float, 1>& a, int n) {
            io.write(tst, "(a)") << title;
            auto write = io.write(tst, "(10f12.5)");
            for (int iloc = 1; iloc <= n; ++iloc) {
                write << a(iloc);
            }
        };
        write_mod("Q_MODIFY: x2_mod", x.x2_mod, x.nlocus);
        write_mod("Q_MODIFY: y2_mod", x.y2_mod, x.nlocus);
        write_mod("Q_MODIFY: x4_mod", x.x4_mod, x.nlocus);
        write_mod("Q_MODIFY: y4_mod", x.y4_mod, x.nlocus);
        write_mod("Q_MODIFY: s_mod", x.s_mod, x.nlocus);
        write_mod("Q_MODIFY: ds_loc", x.ds_loc, nold);
        write_mod("Q_MODIFY: ds_mod", x.ds_mod, x.nlocus);
    }

    for (int iloc = 1; iloc <= x.nlocus; ++iloc) {
        x.k2x = x.x2_mod(iloc);
        x.k2y = x.y2_mod(iloc);
        x.k4x = x.x4_mod(iloc);
        x.k4y = x.y4_mod(iloc);

        const float k2m = math::sqrt((x.k2x * x.k2x) + (x.k2y * x.k2y));
        const float k4m = math::sqrt((x.k4x * x.k4x) + (x.k4y * x.k4y));
        const float k2a = math::atan2(x.k2y, x.k2x) * c.rade;
        const float k4a = math::atan2(x.k4y, x.k4x) * c.rade;

        x.k2m_mod(iloc) = k2m;
        x.k4m_mod(iloc) = k4m;
        x.k2a_mod(iloc) = k2a;
        x.k4a_mod(iloc) = k4a;
    }

    if (itest >= 1) {
        const auto write_mod = [&](const char* title, const fortran::Array<float, 1>& a) {
            io.write(tst, "(a)") << title;
            auto write = io.write(tst, "(10f12.5)");
            for (int iloc = 1; iloc <= x.nlocus; ++iloc) {
                write << a(iloc);
            }
        };
        write_mod("Q_MODIFY: k2m_mod", x.k2m_mod);
        write_mod("Q_MODIFY: k2a_mod", x.k2a_mod);
        write_mod("Q_MODIFY: k4m_mod", x.k4m_mod);
        write_mod("Q_MODIFY: k4a_mod", x.k4a_mod);
        io.write(tst, "(a)") << "Q_MODIFY: sym_mod";
        auto write = io.write(tst, "(20f3.0)");
        for (int iloc = 1; iloc <= x.nlocus; ++iloc) {
            write << x.sym_mod(iloc);
        }
    }

    finish();
}

void q_symmetry(model::Modules& m, fortran::Io& io, float k1x, float k1y, float k3x, float k3y,
                const float* k4x_, const float* k4y_, float* symfac_, int nloc) {
    const ArrayView<const float, 1> k4x(k4x_, {nloc});
    const ArrayView<const float, 1> k4y(k4y_, {nloc});
    const ArrayView<float, 1> symfac(symfac_, {nloc});

    q_stack(m, io, "+q_symmetry");

    // SYMFAC is 1 where |k3-k1| < |k4-k1|.
    for (int iloc = 1; iloc <= nloc; ++iloc) {
        symfac(iloc) = 1.F;
    }
    if (m.m_xnldata.iq_sym == 1) {
        const float dk13 = ((k1x - k3x) * (k1x - k3x)) + ((k1y - k3y) * (k1y - k3y));
        for (int iloc = 1; iloc <= nloc; ++iloc) {
            const float dx = k1x - k4x(iloc);
            const float dy = k1y - k4y(iloc);
            const float dk14 = (dx * dx) + (dy * dy);
            if (dk13 >= dk14) {
                symfac(iloc) = 0.F;
            }
        }
    }

    q_stack(m, io, "-q_symmetry");
}

void q_weight(model::Modules& m, fortran::Io& io) {
    auto& x = m.m_xnldata;

    q_stack(m, io, "+q_weight");

    const int itest = x.iq_test;

    for (int iloc = 1; iloc <= x.nlocus; ++iloc) {
        const float k2m = x.k2m_mod(iloc);
        const float k2a = x.k2a_mod(iloc);
        const float k4m = x.k4m_mod(iloc);
        const float k4a = x.k4a_mod(iloc);

        x.wt_k2(iloc) = 0.F;
        x.wt_k4(iloc) = 0.F;

        // The directional weights.
        x.wa_k2(iloc) = ((k2a - x.q_ang1) / x.q_deltad) + 1.F;
        x.wa_k4(iloc) = ((k4a - x.q_ang1) / x.q_deltad) + 1.F;

        // The position of k2 in the wave number grid and its weight.
        if (x.iq_disp == 1 && x.iq_geom == 1) {
            // Deep water, and loci scaled geometrically.
            x.wk_k2(iloc) = 1.F + (math::log(k2m / x.kqmin) / math::log(x.q_kfac));
            x.wt_k2(iloc) = 1.F;
            x.wk_k4(iloc) = 1.F + (math::log(k4m / x.kqmin) / math::log(x.q_kfac));
            x.wt_k4(iloc) = 1.F;

            // The logarithmic spacing as a linear one.
            float ff = x.wk_k2(iloc);
            float gg = static_cast<float>(fortran::floor(ff));
            x.wk_k2(iloc) = gg + ((math::pow(x.q_kfac, ff - gg) - 1.F) / (x.q_kfac - 1.F));

            ff = x.wk_k4(iloc);
            gg = static_cast<float>(fortran::floor(ff));
            x.wk_k4(iloc) = gg + ((math::pow(x.q_kfac, ff - gg) - 1.F) / (x.q_kfac - 1.F));
        } else {
            // In finite depth, a search of the position of the wave number
            // in the grid, which is not geometric.
            int jpos = 1;
            while (k2m > x.q_k(jpos)) {
                jpos = jpos + 1;
                if (jpos > x.nkq) {
                    break;
                }
            }

            if (k2m <= x.q_k(1)) {
                x.wk_k2(iloc) = k2m / x.q_k(1);
                x.wt_k2(iloc) = 0.F;
            } else if (k2m < x.q_k(x.nkq) && k2m > x.q_k(1)) {
                const float dk = x.q_k(jpos) - x.q_k(jpos - 1);
                x.wk_k2(iloc) = static_cast<float>(jpos - 1) + ((k2m - x.q_k(jpos - 1)) / dk);
                x.wt_k2(iloc) = 1.F;
            } else if (k2m >= x.q_k(x.nkq)) {
                // mod_xnl4v5.f90:7117: minss, WK_MAX the source.
                x.wk_k2(iloc) = fortran::minss(
                    static_cast<float>(x.nkq) + ((k2m - x.q_k(x.nkq)) / x.q_sk(x.nkq)), x.wk_max);
                // Minus 1 for the Jacobian from (kx,ky) to the polar k-grid.
                x.wt_k2(iloc) = math::pow(k2m / x.q_k(x.nkq), x.qk_tail - 1.F);
            }

            // The position of k4 in the wave number grid and its weight.
            jpos = 1;
            while (k4m > x.q_k(jpos)) {
                jpos = jpos + 1;
                if (jpos > x.nkq) {
                    break;
                }
            }

            if (k4m <= x.q_k(1)) {
                x.wk_k4(iloc) = k4m / x.q_k(1);
                x.wt_k4(iloc) = 0.F;
            } else if (k4m < x.q_k(x.nkq) && k4m > x.q_k(1)) {
                const float dk = x.q_k(jpos) - x.q_k(jpos - 1);
                x.wk_k4(iloc) = static_cast<float>(jpos - 1) + ((k4m - x.q_k(jpos - 1)) / dk);
                x.wt_k4(iloc) = 1.F;
            } else if (k4m >= x.q_k(x.nkq)) {
                // mod_xnl4v5.f90:7141: minss, WK_MAX the source.
                x.wk_k4(iloc) = fortran::minss(
                    static_cast<float>(x.nkq) + ((k4m - x.q_k(x.nkq)) / x.q_sk(x.nkq)), x.wk_max);
                x.wt_k4(iloc) = math::pow(k4m / x.q_k(x.nkq), x.qk_tail - 1.F);
            }
        }

        if (itest >= 1) {
            io.write(x.luq_tst, "(a,i3,10f12.4)")
                << "Q_WEIGHT: i k2m k2a wk2 wa2 wt2(+4):" << iloc << k2m << k2a << x.wk_k2(iloc)
                << x.wa_k2(iloc) << x.wt_k2(iloc) << k4m << k4a << x.wk_k4(iloc) << x.wa_k4(iloc)
                << x.wt_k4(iloc);
        }
    }

    q_stack(m, io, "-q_weight");
}

void q_chkres(model::Modules& m, float k1x, float k1y, float k2x, float k2y, float k3x, float k3y,
              float k4x, float k4y, float dep, float& sum_kx, float& sum_ky, float& sum_w) {
    sum_kx = (k1x + k2x) - (k3x + k4x);
    sum_ky = (k1y + k2y) - (k3y + k4y);

    // The radian frequencies of the dispersion relation in use.
    const float w1 = x_disper(m, math::sqrt((k1x * k1x) + (k1y * k1y)), dep);
    const float w2 = x_disper(m, math::sqrt((k2x * k2x) + (k2y * k2y)), dep);
    const float w3 = x_disper(m, math::sqrt((k3x * k3x) + (k3y * k3y)), dep);
    const float w4 = x_disper(m, math::sqrt((k4x * k4x) + (k4y * k4y)), dep);

    sum_w = (w1 + w2) - (w3 + w4);
}

}  // namespace barracuda::swan
