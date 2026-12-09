// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/surf_rough_ecmwf.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

// SURF_ROUGH_ECMWF from a positive ust: the friction velocity from the stress
// the waves support, by bisection on the roughness length. The sweep never
// gets here, as SWOMPU gives WINDP1 a friction velocity of 1.E-15, so only
// the host compiles and runs it.
#ifndef __CUDA_ARCH__
namespace {

void surf_rough_ecmwf_from_stress(const model::Swcomm3& c, float u, float& ust, const float* s_in_,
                                  const float* spcsig_, const float* kwave_) {
    using fortran::powi;
    constexpr int mgenr = model::Swcomm3::mgenr;
    const fortran::ArrayView<const float, 3> s_in(s_in_, {c.mdc, c.msc, mgenr});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c.msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {c.msc, c.icmax});

    constexpr float g = 9.81F;
    constexpr float capa = 0.4F;
    constexpr float pii = 3.141517F;
    constexpr float afa = 0.01F;
    constexpr float rhow = 1025.0F;
    constexpr float rhoa = 1.28F;

    const int ndir = c.mdc;
    const int nf_old = c.msc;

    // Number of frequencies up to 10 Hz. If 100 steps of FRAT do not get
    // there, SWAN leaves NF_NEW at -99 and writes past arrays of size 0; if
    // NF_NEW exceeds 100, it reads past the end of RDFSIN. Debug builds of
    // the port stop at the bounds checks instead.
    const float frat = c.frintf + 1.0F;
    float freq_tmp = spcsig(nf_old) / (2.0F * pii);
    int nf_new = -99;
    for (int is = nf_old + 1; is <= nf_old + 100; ++is) {
        freq_tmp = freq_tmp * frat;
        if (freq_tmp > 10.0F) {
            nf_new = is;
            break;
        }
    }

    const auto n = static_cast<std::size_t>(std::max(nf_new, 0));
    std::vector<float> cinv_l_(n, 0.F);
    std::vector<float> sigma_l_(n, 0.F);
    std::vector<float> df_l_(n, 0.F);
    std::vector<float> s_in_l_(static_cast<std::size_t>(ndir) * n * mgenr, 0.F);
    const fortran::ArrayView<float, 1> cinv_l(cinv_l_.data(), {nf_new});
    const fortran::ArrayView<float, 1> sigma_l(sigma_l_.data(), {nf_new});
    const fortran::ArrayView<float, 1> df_l(df_l_.data(), {nf_new});
    const fortran::ArrayView<float, 3> s_in_l(s_in_l_.data(), {ndir, nf_new, mgenr});

    for (int is = 1; is <= nf_old; ++is) {
        sigma_l(is) = spcsig(is);
    }
    for (int is = 1; is <= nf_old; ++is) {
        cinv_l(is) = kwave(is, 1) / spcsig(is);
    }
    for (int is = 1; is <= nf_old; ++is) {
        for (int idir = 1; idir <= ndir; ++idir) {
            for (int ii = 1; ii <= mgenr; ++ii) {
                s_in_l(idir, is, ii) = s_in(idir, is, ii);
            }
        }
    }

    // High-frequency tail in deep water. S_IN is the wind input over the
    // frequency, so it falls as f**-3. S_IN(NF_OLD) has already been reduced
    // by RDFSIN(NF_OLD), so that is undone before the tail's own reduction.
    for (int is = nf_old + 1; is <= nf_new; ++is) {
        sigma_l(is) = sigma_l(is - 1) * frat;
        cinv_l(is) = sigma_l(is) * 0.102F;
        for (int idir = 1; idir <= ndir; ++idir) {
            for (int ii = 1; ii <= mgenr; ++ii) {
                s_in_l(idir, is, ii) = ((s_in_l(idir, nf_old, ii) / c.rdfsin(nf_old)) *
                                        powi<3>(sigma_l(nf_old) / sigma_l(is))) *
                                       c.rdfsin(is);
            }
        }
    }

    // Stress supported by the waves.
    float tau_wav = 0.0F;
    for (int idir = 1; idir <= ndir; ++idir) {
        for (int is = 1; is <= nf_new; ++is) {
            df_l(is) = sigma_l(is) * c.frintf;
            tau_wav = tau_wav + (((((rhow * g) * s_in_l(idir, is, 1)) * cinv_l(is)) * sigma_l(is)) *
                                 df_l(is)) *
                                    c.ddir;
        }
    }

    // Roughness length from the stress, then bisection on it until the
    // logarithmic profile gives the wind speed. As in SWAN, the loop never
    // ends if the bracket narrows to two adjacent floats and (A+B)/2 keeps
    // rounding to an end outside the tolerance. That happens when the first
    // guess is just above the root but more than 1E-6 from it, as with UST
    // from this routine's previous result, and for winds above about
    // 114 m/s, which no Z0 up to 0.1 reaches.
    float z0 = (afa * (ust * ust)) / g;
    float tau_total = rhoa * (ust * ust);
    float ze = z0 / math::sqrt(1.F - tau_wav / tau_total);
    float x = (math::sqrt((g * z0) / afa) * math::log(((10.0F + ze) - z0) / z0)) / capa - u;

    if (!(std::abs(x) < 1E-6F)) {
        float a = 0.F;
        float b = 0.F;
        if (x > 0.0F) {
            a = 0.F;
            b = z0;
        } else {
            a = z0;
            b = 0.1F;
        }
        do {
            z0 = (a + b) / 2.F;
            ust = math::sqrt((z0 * g) / afa);
            tau_total = rhoa * (ust * ust);
            ze = z0 / math::sqrt(1.F - tau_wav / tau_total);
            x = (math::sqrt((g * z0) / afa) * math::log(((10.0F + ze) - z0) / z0)) / capa - u;
            if (x > 0.0F) {
                b = (a + b) / 2.F;
            } else {
                a = (a + b) / 2.F;
            }
        } while (std::abs(x) > u * 1E-6F || x < 0.F);
    }

    ust = math::sqrt((z0 * g) / afa);
}

}  // namespace
#endif

namespace {

// SURF_ROUGH_ECMWF for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void surf_rough_ecmwf_body(M& m, float u, float& ust, const float* s_in_,
                                        const float* spcsig_, const float* kwave_, float& /*cd*/) {
    using fortran::powi;
    constexpr float g = 9.81F;

    // Drag coefficient from the wind speed alone.
    float cdftn = 0.F;
    if (u <= 0.F) {
        cdftn = 0.000001F;  // SWAN also sets Z0FTN, which it does not use.
    } else if (u <= 12.5F) {
        const float z0ftn = (0.0185F / g) * powi<2>((0.001F * u) * u + 0.028F * u);
        cdftn = (0.4F * 0.4F) * powi<-2>(math::log(10.F / z0ftn));
    } else {
        const float z0ftn = (0.085F * u - 0.58F) * 0.001F;
        cdftn = (0.4F * 0.4F) * powi<-2>(math::log(10.F / z0ftn));
    }

    if (ust <= 1E-10F) {
        const float cdrag = cdftn;
        ust = math::sqrt(cdrag) * u;
        return;
    }

    BARRACUDA_HOST_ONLY_CALL(
        surf_rough_ecmwf_from_stress(m.swcomm3, u, ust, s_in_, spcsig_, kwave_));
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void surf_rough_ecmwf(model::Sweep& m, float u, float& ust, const float* s_in_,
                                   const float* spcsig_, const float* kwave_, float& cd) {
    surf_rough_ecmwf_body(m, u, ust, s_in_, spcsig_, kwave_, cd);
}
#endif

void surf_rough_ecmwf(model::Modules& m, float u, float& ust, const float* s_in,
                      const float* spcsig, const float* kwave, float& cd) {
    surf_rough_ecmwf_body(m, u, ust, s_in, spcsig, kwave, cd);
}

}  // namespace barracuda::swan
