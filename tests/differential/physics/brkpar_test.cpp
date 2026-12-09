// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BRKPAR against the reference, for every ISURF formulation and one SWAN
// does not define (which leaves brcoef as it was), each with IDISRF 0 and 1.
// The grids put an octave 6, about 6 (where the truncation of LOG(2)/FRINTF
// is decided by rounding) and 0 frequency bins above the peak. Spectra are
// JONSWAP, alone or with a wind sea up to an octave above, single-direction
// (whose spread may round past 1), or empty except under ISURF 7, where SWAN
// then compares undefined values. Bottoms are flat or slope either way up to
// 1:1, depths may be negative, and the breaker parameters range wide enough
// to reach both sides of each limit and test; PSURF(8) is sometimes small
// enough that ISURF 2's floor on the slope shows. Some spectra put the energy
// an octave above the peak within 1% of ISURF 7's threshold.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/brkpar.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void brkpar_(float* brcoef, const float* ecos, const float* esin, const float* ac2,
                        const float* spcsig, const float* dep2, const float* botlv,
                        const float* rdx, const float* rdy, const float* kwave, const int* iddlow,
                        const int* iddtop, const float* fdir, float* kteta);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

void check_grid(int msc, int mdc, float flow, float fhigh) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto spectrum = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);

    const int samples = 700;
    std::vector<float> brcoef;
    std::vector<float> brcoef_ref;
    std::vector<float> kteta;
    std::vector<float> kteta_ref;
    brcoef.reserve(samples);
    brcoef_ref.reserve(samples);
    kteta.reserve(samples);
    kteta_ref.reserve(samples);
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        c.isurf = 1 + sample % 7;
        c.idisrf = (sample / 7) % 2;
        // Mostly the ranges SWAN's defaults sit in, sometimes negative.
        const bool wide = sample % 5 == 0;
        for (int i = 1; i <= model::Swcomm3::msurf; ++i) {
            c.psurf(i) = uniform(rng, wide ? -0.5F : 0.F, 1.5F);
        }
        // Down to where the slope's floor of 1E-6 shows.
        c.psurf(8) = (sample / 2) % 3 == 0 ? log_uniform(rng, 1.E-8F, 1.E-5F)
                                           : log_uniform(rng, 1.E-4F, 0.1F);
        c.psurf(15) = log_uniform(rng, 5.F, 90.F);
        m.m_wcap.km_wam = log_uniform(rng, 1.E-3F, 2.F);
        // Now and then a NaN coefficient: PSURF(5) with ISURF 3, which
        // MIN(1.2,BRCOEF) drops, or PSURF(15), which MAX(1.,DSPR/...) drops.
        if (sample % 21 == 9) {
            c.psurf(5) = differential::kNaN;
        } else if (c.idisrf == 1 && sample % 3 == 1) {
            c.psurf(15) = differential::kNaN;
        }
        differential::store(m);

        // The spectrum at KCGRD(1); the other points stay empty.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd), 0.F);
        const int shape = (sample / 14) % 6;
        if (shape != 0 || c.isurf == 7) {
            physics_test::SeaState s;
            s.hs = log_uniform(rng, 0.05F, 8.F);
            s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
            s.dir = uniform(rng, 0.F, c.pi2);
            s.spread = log_uniform(rng, 1.F, 40.F);
            std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
            if (shape == 1 || shape == 2) {
                physics_test::SeaState sea = s;
                sea.hs = s.hs * uniform(rng, 0.3F, 1.5F);
                sea.fp = s.fp * uniform(rng, 1.5F, 2.5F);
                sea.dir = uniform(rng, 0.F, c.pi2);
                const std::vector<float> wind = physics_test::jonswap(m, grid, sea, rng);
                for (std::size_t i = 0; i < point.size(); ++i) {
                    point[i] = point[i] + wind[i];
                }
            } else if (shape == 4) {
                // An octave above the peak, 0.35 of the peak's energy give or
                // take 1%: ISURF 7's threshold.
                const auto bins = static_cast<std::size_t>(mdc);
                std::vector<double> ed(static_cast<std::size_t>(msc), 0.);
                for (std::size_t i = 0; i < point.size(); ++i) {
                    ed[i / bins] +=
                        static_cast<double>(point[i]) * static_cast<double>(grid.spcsig[i / bins]);
                }
                const auto peak =
                    static_cast<std::size_t>(std::max_element(ed.begin(), ed.end()) - ed.begin());
                const auto is2 = static_cast<std::size_t>(math::log(2.F) / c.frintf);
                if (is2 > 0 && peak + is2 + 1 < ed.size()) {
                    const double target =
                        (0.35 * ed[peak]) * static_cast<double>(1.F + uniform(rng, -0.01F, 0.01F));
                    for (std::size_t j = peak + is2; j <= peak + is2 + 1; ++j) {
                        const double scale = ed[j] > 0. ? target / ed[j] : 0.;
                        for (std::size_t id = 0; id < bins; ++id) {
                            float& value = point[j * bins + id];
                            value = static_cast<float>(static_cast<double>(value) * scale);
                        }
                    }
                }
            } else if (shape == 3) {
                // All energy in the direction nearest the mean.
                const auto keep = static_cast<std::size_t>(std::lround(s.dir / c.ddir)) %
                                  static_cast<std::size_t>(mdc);
                for (std::size_t i = 0; i < point.size(); ++i) {
                    if (i % static_cast<std::size_t>(mdc) != keep) {
                        point[i] = 0.F;
                    }
                }
            }
            std::copy(point.begin(), point.end(),
                      ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));
        }

        const float depth = log_uniform(rng, 0.01F, 1000.F);
        std::vector<float> dep2(static_cast<std::size_t>(mcgrd), depth);
        if (sample % 13 == 5) {
            dep2[k1] = -uniform(rng, 0.01F, 2.F);
        }
        const float dx = log_uniform(rng, 10.F, 1000.F);
        const float slope = sample % 9 == 0 ? 0.F : log_uniform(rng, 1.E-8F, 1.F);
        std::vector<float> botlv(static_cast<std::size_t>(mcgrd));
        for (float& level : botlv) {
            level = depth + (slope * dx) * uniform(rng, -1.F, 1.F);
        }
        std::vector<float> rdx(model::Swcomm3::micmax);
        std::vector<float> rdy(model::Swcomm3::micmax);
        for (std::size_t k = 0; k < rdx.size(); ++k) {
            rdx[k] = uniform(rng, -1.F, 1.F) / dx;
            rdy[k] = uniform(rng, -1.F, 1.F) / dx;
        }

        // KWAVE(MSC,MICMAX): wave numbers at the point, then other points'.
        std::vector<float> kwave(static_cast<std::size_t>(msc) * model::Swcomm3::micmax);
        std::vector<float> cg(static_cast<std::size_t>(msc));
        std::vector<float> n(cg.size());
        std::vector<float> nd(cg.size());
        kscip1(m, io, msc, grid.spcsig.data(), depth, kwave.data(), cg.data(), n.data(), nd.data());
        for (std::size_t i = static_cast<std::size_t>(msc); i < kwave.size(); ++i) {
            kwave[i] = log_uniform(rng, 1.E-3F, 10.F);
        }

        const int iddlow = 1;
        const int iddtop = mdc;
        const float fdir = 0.F;
        float port = -7.F;
        float reference = -7.F;
        float port_kteta = -7.F;
        float reference_kteta = -7.F;
        brkpar(m, io, port, grid.ecos(), grid.esin(), ac2.data(), grid.spcsig.data(), dep2.data(),
               botlv.data(), rdx.data(), rdy.data(), kwave.data(), iddlow, iddtop, fdir,
               port_kteta);
        brkpar_(&reference, grid.ecos(), grid.esin(), ac2.data(), grid.spcsig.data(), dep2.data(),
                botlv.data(), rdx.data(), rdy.data(), kwave.data(), &iddlow, &iddtop, &fdir,
                &reference_kteta);
        brcoef.push_back(port);
        brcoef_ref.push_back(reference);
        kteta.push_back(port_kteta);
        kteta_ref.push_back(reference_kteta);
    }
    EXPECT_EQ(differential::mismatches<float>(brcoef, brcoef_ref), "");
    EXPECT_EQ(differential::mismatches<float>(kteta, kteta_ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Brkpar, MatchesReference) {
    // An octave is 6.7 bins.
    check_grid(32, 36, 0.04F, 1.F);
    // An octave is 6 bins, up to rounding: the ratio of the frequencies is 2**5.
    check_grid(31, 36, 0.04F, 1.28F);
    // An octave is less than 1 bin.
    check_grid(4, 12, 0.04F, 1.F);
}

}  // namespace
}  // namespace barracuda::swan
