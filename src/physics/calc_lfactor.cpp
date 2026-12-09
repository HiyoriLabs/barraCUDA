// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/calc_lfactor.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD int lfactor_frequencies(int nf_old, float sigma_last, float frintf) {
    const float pi = 2.0F * math::acos(0.0F);
    const float frat = frintf + 1.0F;
    float freq_tmp = sigma_last / (2.0F * pi);
    for (int is = nf_old + 1; is <= nf_old + 100; ++is) {
        freq_tmp = freq_tmp * frat;
        if (freq_tmp > 10.0F) {
            return is;
        }
    }
    return -99;
}

namespace {

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void calc_tau_total_body(
    M& m, fortran::Io& io, float& tau_total, fortran::ArrayView<float, 1> lfactor, float reduc,
    fortran::ArrayView<const float, 2> s_in, fortran::ArrayView<const float, 1> df,
    fortran::ArrayView<const float, 1> cinv, float wind10, float grav, float rhow,
    fortran::ArrayView<const float, 2> spcdir, float ddir_rad, bool vector_tau, bool true_u10,
    float ufric, float tau_visc_x, float tau_visc_y, float& tau_sin_x, float& tau_sin_y,
    float taux_l, float tauy_l, fortran::ArrayView<const float, 1> /*sigma*/, bool /*testfl*/);

// CALC_LFACTOR for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void calc_lfactor_body(M& m, fortran::Io& io, float taux_linear, float tauy_linear,
                                    fortran::ArrayView<float, 1> lfactor_l,
                                    fortran::ArrayView<const float, 2> s_in, float ufric,
                                    fortran::ArrayView<const float, 1> pwind, float ddir_rad,
                                    fortran::ArrayView<const float, 1> sigma_s, float frintf,
                                    fortran::ArrayView<const float, 1> cinv_s, float grav,
                                    float wind10, bool testfl,
                                    fortran::ArrayView<const float, 2> spcdir, bool vector_tau,
                                    bool true_u10, float ctheta_wind, float stheta_wind,
                                    float& ze) {
    const auto ndir = static_cast<int>(s_in.ubound(0));
    const auto nf_old = static_cast<int>(s_in.ubound(1));
    const float pi = 2.0F * math::acos(0.0F);

    const float afa = 0.01F;

    // The first frequency above 10 Hz. If none of the next 100 is, SWAN
    // leaves NF_NEW at -99 and writes past the arrays it allocates with it;
    // the bounds checks of a debug build stop there, and the CUDA backend
    // refuses such a grid.
    const float frat = frintf + 1.0F;
    const int nf_new = lfactor_frequencies(nf_old, sigma_s(nf_old), frintf);

    fortran::Automatic<float, 2> s_in_l({ndir, nf_new});
    fortran::Automatic<float, 1> s_in1d_l({nf_new});
    fortran::Automatic<float, 1> df({nf_new});
    fortran::Automatic<float, 1> cinv_l({nf_new});
    fortran::Automatic<float, 1> sigma_l({nf_new});

    fortran::do_concurrent(1, nf_old, [&](int is) { sigma_l(is) = sigma_s(is); });
    fortran::do_concurrent(1, nf_old, [&](int is) { cinv_l(is) = cinv_s(is); });
    fortran::do_concurrent(1, ndir, 1, nf_old,
                           [&](int idir, int is) { s_in_l(idir, is) = s_in(idir, is); });

    // The tail, each frequency from the one before: every lane of a warp
    // runs it all, storing the same values.
    for (int is = nf_old + 1; is <= nf_new; ++is) {
        sigma_l(is) = sigma_l(is - 1) * frat;
        cinv_l(is) = sigma_l(is) * 0.102F;
        for (int idir = 1; idir <= ndir; ++idir) {
            const float ratio = sigma_l(nf_old) / sigma_l(is);
            s_in_l(idir, is) = s_in_l(idir, nf_old) * (ratio * ratio);
        }
    }

    fortran::do_concurrent(1, ndir, 1, nf_new, [&](int idir, int is) {
        s_in_l(idir, is) = s_in_l(idir, is) * (2.0F * pi);
    });
    // SWAN sums S_IN_L over directions into S_IN1D_L here and at once sets
    // it to zero again; DDIR_DEG below is never used either.

    const float rhoa = pwind(16);
    const float rhow = pwind(17);

    const float tau_total_max = (ufric * ufric) * rhoa;

    // SdsBabanin.f90:991: minss, 14.66666666 the source.
    const float u10proxy = fortran::minss(wind10, 14.66666666F);
    float tau_visc = (1.408e-3F) * (u10proxy * u10proxy) - (6.4e-5F) * fortran::powi<3>(u10proxy);
    // SdsBabanin.f90:1001: minss, 0.9*tau_total_max the source.
    tau_visc = fortran::minss(tau_visc, (0.9F * tau_total_max));

    const float tau_visc_x = tau_visc * ctheta_wind;
    const float tau_visc_y = tau_visc * stheta_wind;

    fortran::do_concurrent(1, nf_new, [&](int is) {
        const float dsigma = sigma_l(is) * frintf;
        df(is) = dsigma / (2.0F * pi);
    });

    const fortran::ArrayView<const float, 2> s_in_lv(s_in_l.data(), {ndir, nf_new});
    const fortran::ArrayView<const float, 1> dfv(df.data(), {nf_new});
    const fortran::ArrayView<const float, 1> cinv_lv(cinv_l.data(), {nf_new});
    const fortran::ArrayView<const float, 1> sigma_lv(sigma_l.data(), {nf_new});
    float tau_total = 0.F;
    float tau_sin_x = 0.F;
    float tau_sin_y = 0.F;
    const auto tau_total_for = [&](float reduc) {
        calc_tau_total_body(m, io, tau_total, lfactor_l, reduc, s_in_lv, dfv, cinv_lv, wind10, grav,
                            rhow, spcdir, ddir_rad, vector_tau, true_u10, ufric, tau_visc_x,
                            tau_visc_y, tau_sin_x, tau_sin_y, taux_linear, tauy_linear, sigma_lv,
                            testfl);
    };

    float reduc = 0.0F;
    tau_total_for(reduc);

    if (tau_total < tau_total_max || tau_total < 1E-10F) {
        fortran::do_concurrent(1, nf_old, [&](int is) { lfactor_l(is) = 1.0F; });
        fortran::do_concurrent(nf_old + 1, nf_new, [&](int is) { lfactor_l(is) = 0.0F; });
        return;
    }

    reduc = 0.05F;
    tau_total_for(reduc);
    float err = tau_total - tau_total_max;
    float sign_new = fortran::sign(1.0F, err);
    int slow_down = 0;
    float rchange = 2.0F;
    int isol = 0;

    for (int iter = 1; iter <= 50; ++iter) {
        if (tau_total > tau_total_max) {
            reduc = reduc * rchange;
        } else {
            reduc = reduc / rchange;
        }
        tau_total_for(reduc);
        err = tau_total - tau_total_max;
        const float sign_old = sign_new;
        sign_new = fortran::sign(1.0F, err);

        if (sign_new != sign_old) {
            slow_down = 1;
        }
        if (slow_down == 1) {
            rchange = 0.5F * (1.0F + rchange);
        }

        if ((std::abs(err) / tau_total_max) < 5.E-04F) {
            isol = 1;
            break;
        }
    }

    if (isol == 0) {
        // WRITE(*,*) writes to unit 6.
        if ((std::abs(err) / tau_total_max) >= 0.001F) {
            io.write(6, "*") << "warning: no solution found";
            io.write(6, "*") << "  tau_total = " << tau_total
                             << " tau_total_max = " << tau_total_max << " err = " << err
                             << "(abs(err)/tau_total_max)  = " << (std::abs(err) / tau_total_max);
        }
        if (std::isnan(tau_total)) {
            io.write(6, "*") << "stopping due to tau_total=NaN";
            BARRACUDA_HOST_ONLY_CALL(std::exit(0));  // STOP
        }
    }

    fortran::do_concurrent(1, nf_new, [&](int is) {
        float sum = 0.F;
        for (int idir = 1; idir <= ndir; ++idir) {
            sum = sum + s_in_l(idir, is);
        }
        s_in1d_l(is) = sum * ddir_rad;
    });

    float tau_wav = 0.0F;
    for (int is = 1; is <= nf_new; ++is) {
        tau_wav =
            tau_wav + ((((rhow * grav) * s_in1d_l(is)) * lfactor_l(is)) * cinv_l(is)) * df(is);
    }

    const float z0 = (afa * (ufric * ufric)) / grav;
    ze = z0 / math::sqrt(1.F - tau_wav / tau_total);
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void calc_lfactor(model::Sweep& m, fortran::Io& io, float taux_linear,
                               float tauy_linear, fortran::ArrayView<float, 1> lfactor_l,
                               fortran::ArrayView<const float, 2> s_in, float ufric,
                               fortran::ArrayView<const float, 1> pwind, float ddir_rad,
                               fortran::ArrayView<const float, 1> sigma_s, float frintf,
                               fortran::ArrayView<const float, 1> cinv_s, float grav, float wind10,
                               bool testfl, fortran::ArrayView<const float, 2> spcdir,
                               bool vector_tau, bool true_u10, float ctheta_wind, float stheta_wind,
                               float& ze) {
    calc_lfactor_body(m, io, taux_linear, tauy_linear, lfactor_l, s_in, ufric, pwind, ddir_rad,
                      sigma_s, frintf, cinv_s, grav, wind10, testfl, spcdir, vector_tau, true_u10,
                      ctheta_wind, stheta_wind, ze);
}
#endif

void calc_lfactor(model::Modules& m, fortran::Io& io, float taux_linear, float tauy_linear,
                  fortran::ArrayView<float, 1> lfactor_l, fortran::ArrayView<const float, 2> s_in,
                  float ufric, fortran::ArrayView<const float, 1> pwind, float ddir_rad,
                  fortran::ArrayView<const float, 1> sigma_s, float frintf,
                  fortran::ArrayView<const float, 1> cinv_s, float grav, float wind10, bool testfl,
                  fortran::ArrayView<const float, 2> spcdir, bool vector_tau, bool true_u10,
                  float ctheta_wind, float stheta_wind, float& ze) {
    calc_lfactor_body(m, io, taux_linear, tauy_linear, lfactor_l, s_in, ufric, pwind, ddir_rad,
                      sigma_s, frintf, cinv_s, grav, wind10, testfl, spcdir, vector_tau, true_u10,
                      ctheta_wind, stheta_wind, ze);
}

namespace {

// CALC_TAU_TOTAL for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void calc_tau_total_body(
    M& m, fortran::Io& io, float& tau_total, fortran::ArrayView<float, 1> lfactor, float reduc,
    fortran::ArrayView<const float, 2> s_in, fortran::ArrayView<const float, 1> df,
    fortran::ArrayView<const float, 1> cinv, float wind10, float grav, float rhow,
    fortran::ArrayView<const float, 2> spcdir, float ddir_rad, bool vector_tau, bool true_u10,
    float ufric, float tau_visc_x, float tau_visc_y, float& tau_sin_x, float& tau_sin_y,
    float taux_l, float tauy_l, fortran::ArrayView<const float, 1> /*sigma*/, bool /*testfl*/) {
    const auto nf = static_cast<int>(df.size());
    const auto ndir = static_cast<int>(s_in.ubound(0));

    fortran::Automatic<float, 1> uoverc({nf});
    fortran::Automatic<float, 1> aexp({nf});
    fortran::Automatic<float, 2> s_in_red({ndir, nf});

    float temp2 = 0.F;
    if (true_u10) {
        temp2 = wind10;
    } else {
        temp2 = m.swcomm3.wndscl * ufric;
    }
    fortran::do_concurrent(1, nf, [&](int is) { uoverc(is) = temp2 * cinv(is); });
    fortran::do_concurrent(1, nf,
                           [&](int is) { aexp(is) = math::exp((1.F - uoverc(is)) * reduc); });

    fortran::do_concurrent(1, nf, [&](int is) {
        // SdsBabanin.f90:1327: minss, 1.0 the source.
        lfactor(is) = fortran::minss(aexp(is), 1.0F);
        for (int idir = 1; idir <= ndir; ++idir) {
            s_in_red(idir, is) = s_in(idir, is) * lfactor(is);
        }
    });

    tau_sin_x = 0.0F;
    tau_sin_y = 0.0F;
    float tau_sin_scalar = 0.0F;
    for (int is = 1; is <= nf; ++is) {
        for (int idir = 1; idir <= ndir; ++idir) {
            const float ctheta = spcdir(idir, 2);
            const float stheta = spcdir(idir, 3);
            tau_sin_scalar =
                tau_sin_scalar +
                ((((rhow * grav) * s_in_red(idir, is)) * cinv(is)) * df(is)) * ddir_rad;
            tau_sin_x =
                tau_sin_x +
                (((((rhow * grav) * s_in_red(idir, is)) * cinv(is)) * df(is)) * ctheta) * ddir_rad;
            tau_sin_y =
                tau_sin_y +
                (((((rhow * grav) * s_in_red(idir, is)) * cinv(is)) * df(is)) * stheta) * ddir_rad;
        }
    }

    if (vector_tau) {
        const float tau_total_x = (tau_sin_x + tau_visc_x) + taux_l;
        const float tau_total_y = (tau_sin_y + tau_visc_y) + tauy_l;
        tau_total = math::sqrt(tau_total_x * tau_total_x + tau_total_y * tau_total_y);
    } else {
        tau_total = tau_sin_scalar + math::sqrt(tau_visc_x * tau_visc_x + tau_visc_y * tau_visc_y);
    }

    // NaN or infinity.
    const bool is_this_a_nan = !(tau_total >= -std::numeric_limits<float>::max() &&
                                 tau_total <= std::numeric_limits<float>::max());
    if (is_this_a_nan) {
        // WRITE(*,*) writes to unit 6.
        io.write(6, "*") << "UFRIC = " << ufric;
        io.write(6, "*") << "stopping ; tau_total = " << tau_total;
        BARRACUDA_HOST_ONLY_CALL(std::exit(0));  // STOP
    }
}

}  // namespace

BARRACUDA_HD void calc_tau_total(
    model::Sweep& m, fortran::Io& io, float& tau_total, fortran::ArrayView<float, 1> lfactor,
    float reduc, fortran::ArrayView<const float, 2> s_in, fortran::ArrayView<const float, 1> df,
    fortran::ArrayView<const float, 1> cinv, float wind10, float grav, float rhow,
    fortran::ArrayView<const float, 2> spcdir, float ddir_rad, bool vector_tau, bool true_u10,
    float ufric, float tau_visc_x, float tau_visc_y, float& tau_sin_x, float& tau_sin_y,
    float taux_l, float tauy_l, fortran::ArrayView<const float, 1> sigma, bool testfl) {
    calc_tau_total_body(m, io, tau_total, lfactor, reduc, s_in, df, cinv, wind10, grav, rhow,
                        spcdir, ddir_rad, vector_tau, true_u10, ufric, tau_visc_x, tau_visc_y,
                        tau_sin_x, tau_sin_y, taux_l, tauy_l, sigma, testfl);
}

void calc_tau_total(model::Modules& m, fortran::Io& io, float& tau_total,
                    fortran::ArrayView<float, 1> lfactor, float reduc,
                    fortran::ArrayView<const float, 2> s_in, fortran::ArrayView<const float, 1> df,
                    fortran::ArrayView<const float, 1> cinv, float wind10, float grav, float rhow,
                    fortran::ArrayView<const float, 2> spcdir, float ddir_rad, bool vector_tau,
                    bool true_u10, float ufric, float tau_visc_x, float tau_visc_y,
                    float& tau_sin_x, float& tau_sin_y, float taux_l, float tauy_l,
                    fortran::ArrayView<const float, 1> sigma, bool testfl) {
    calc_tau_total_body(m, io, tau_total, lfactor, reduc, s_in, df, cinv, wind10, grav, rhow,
                        spcdir, ddir_rad, vector_tau, true_u10, ufric, tau_visc_x, tau_visc_y,
                        tau_sin_x, tau_sin_y, taux_l, tauy_l, sigma, testfl);
}

}  // namespace barracuda::swan
