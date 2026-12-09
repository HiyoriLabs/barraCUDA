#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Realistic spectral grids and spectra for the output tests: the frequencies
// and directions SSFILL (swanpre1.ftn) sets up, and noisy JONSWAP action
// densities on them.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "model/modules.hpp"

namespace barracuda::swan::testing {

inline constexpr float kPi = 3.14159265F;

struct SpectralGrid {
    int mdc = 0;
    int msc = 0;
    std::vector<float> spcsig;  // (msc)
    std::vector<float> spcdir;  // (mdc, 6), column-major
};

// A logarithmic frequency axis from frlow to frhig (Hz) and a full circle of
// mdc directions starting half a bin past alpc (rad), as SWAN computes them.
// Sets mdc, msc, ddir, frintf, frinth, pi and pi2 in m.swcomm3.
inline SpectralGrid spectral_grid(model::Modules& m, int mdc, int msc, float frlow, float frhig,
                                  float alpc) {
    auto& c3 = m.swcomm3;
    c3.pi = kPi;
    c3.pi2 = 2.F * kPi;
    c3.mdc = mdc;
    c3.msc = msc;
    c3.ddir = c3.pi2 / static_cast<float>(mdc);
    const float slow = 2.F * kPi * frlow;
    const float shig = 2.F * kPi * frhig;
    c3.frintf = std::log(shig / slow) / static_cast<float>(msc - 1);
    const float sfac = std::exp(c3.frintf);
    c3.frinth = std::sqrt(sfac);

    SpectralGrid g;
    g.mdc = mdc;
    g.msc = msc;
    g.spcsig.resize(static_cast<std::size_t>(msc));
    g.spcsig[0] = slow;
    for (std::size_t is = 1; is < g.spcsig.size(); ++is) {
        g.spcsig[is] = g.spcsig[is - 1] * sfac;
    }
    const auto n = static_cast<std::size_t>(mdc);
    g.spcdir.resize(6 * n);
    const float spdir1 = alpc + 0.5F * c3.ddir;
    for (std::size_t id = 0; id < n; ++id) {
        const float theta = spdir1 + static_cast<float>(id) * c3.ddir;
        g.spcdir[id] = theta;
        g.spcdir[n + id] = std::cos(theta);
        g.spcdir[2 * n + id] = std::sin(theta);
        g.spcdir[3 * n + id] = g.spcdir[n + id] * g.spcdir[n + id];
        g.spcdir[4 * n + id] = g.spcdir[n + id] * g.spcdir[2 * n + id];
        g.spcdir[5 * n + id] = g.spcdir[2 * n + id] * g.spcdir[2 * n + id];
    }
    return g;
}

// Action densities (mdc, msc) of a JONSWAP spectrum (peak enhancement 3.3)
// with a cos^2 spread about dir (rad), scaled to significant wave height hs
// (m) and peak period tp (s), each value times noise in [0.7, 1.3). The
// directions facing away from dir hold zeros, as in real spectra.
inline std::vector<float> jonswap(const SpectralGrid& g, float hs, float tp, float dir,
                                  std::mt19937& rng) {
    std::uniform_real_distribution<double> noise(0.7, 1.3);
    const auto nd = static_cast<std::size_t>(g.mdc);
    const auto ns = static_cast<std::size_t>(g.msc);
    const double sigp = 2. * static_cast<double>(kPi) / static_cast<double>(tp);
    const double dtheta = 2. * static_cast<double>(kPi) / static_cast<double>(g.mdc);
    std::vector<double> e(nd * ns);
    double m0 = 0.;
    for (std::size_t is = 0; is < ns; ++is) {
        const auto sig = static_cast<double>(g.spcsig[is]);
        const double width = sig <= sigp ? 0.07 : 0.09;
        const double r =
            std::exp(-(sig - sigp) * (sig - sigp) / (2. * width * width * sigp * sigp));
        const double shape =
            std::pow(sig, -5.) * std::exp(-1.25 * std::pow(sigp / sig, 4.)) * std::pow(3.3, r);
        const auto dsig = static_cast<double>(is == 0 ? g.spcsig[1] - g.spcsig[0]
                                                      : g.spcsig[is] - g.spcsig[is - 1]);
        for (std::size_t id = 0; id < nd; ++id) {
            const double spread = std::max(
                0., std::cos(static_cast<double>(g.spcdir[id]) - static_cast<double>(dir)));
            const double value = shape * spread * spread;
            e[is * nd + id] = value;
            m0 += value * dsig * dtheta;
        }
    }
    const double scale = static_cast<double>(hs) * static_cast<double>(hs) / 16. / m0;
    std::vector<float> ac(nd * ns);
    for (std::size_t is = 0; is < ns; ++is) {
        for (std::size_t id = 0; id < nd; ++id) {
            ac[is * nd + id] = static_cast<float>(e[is * nd + id] * scale * noise(rng) /
                                                  static_cast<double>(g.spcsig[is]));
        }
    }
    return ac;
}

}  // namespace barracuda::swan::testing
