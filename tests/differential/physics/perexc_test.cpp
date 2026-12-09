// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PEREXC against the reference: JONSWAP spectra at depths from 1 pm to 1 km,
// random bottom slopes, flat bottoms (the 1.E-8 floor on the slope) and
// empty spectra (no peak frequency).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/perexc.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void perexc_(float* dell, const float* dep2, const float* ac2, const float* spcsig,
                        const float* rdx, const float* rdy, const float* botlv);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

TEST(Perexc, MatchesReference) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, 32, 36);
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto spectrum =
        static_cast<std::size_t>(m.swcomm3.mdc) * static_cast<std::size_t>(m.swcomm3.msc);
    const int samples = 1000;
    std::vector<float> dell;
    std::vector<float> dell_ref;
    dell.reserve(samples);
    dell_ref.reserve(samples);
    for (int sample = 0; sample < samples; ++sample) {
        // At depths below a micrometre K2 - 2*K1 is down to rounding error,
        // and in about 1.5% of cases negative, where LB takes its floor.
        const float depth =
            sample % 2 == 1 ? log_uniform(rng, 1.E-12F, 1.E-6F) : log_uniform(rng, 0.01F, 1000.F);
        const float dx = log_uniform(rng, 10.F, 1000.F);
        const float slope = sample % 7 == 0 ? 0.F : log_uniform(rng, 1.E-5F, 1.F);
        // Only the spectrum at KCGRD(1) is read; the other points stay empty.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd), 0.F);
        if (sample % 50 != 0) {
            physics_test::SeaState s;
            s.hs = log_uniform(rng, 0.05F, 8.F);
            s.fp = log_uniform(rng, 0.05F, 0.5F);
            s.dir = uniform(rng, 0.F, m.swcomm3.pi2);
            const std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
            const auto at = static_cast<std::ptrdiff_t>(spectrum) * (m.swcomm3.kcgrd(1) - 1);
            std::copy(point.begin(), point.end(), ac2.begin() + at);
        }
        std::vector<float> dep2(static_cast<std::size_t>(mcgrd));
        std::vector<float> botlv(static_cast<std::size_t>(mcgrd));
        for (std::size_t ip = 0; ip < botlv.size(); ++ip) {
            dep2[ip] = depth * uniform(rng, 0.9F, 1.1F);
            botlv[ip] = depth + (slope * dx) * uniform(rng, -1.F, 1.F);
        }
        std::vector<float> rdx(model::Swcomm3::micmax);
        std::vector<float> rdy(model::Swcomm3::micmax);
        for (std::size_t k = 0; k < rdx.size(); ++k) {
            rdx[k] = uniform(rng, -1.F, 1.F) / dx;
            rdy[k] = uniform(rng, -1.F, 1.F) / dx;
        }
        // A NaN coefficient of the x derivative now and then, which makes the
        // slope NaN, and MAX(1.E-8,ABS(DDDS)) drops.
        if (sample % 9 == 4) {
            rdx[0] = differential::kNaN;
        }

        float port = -1.F;
        float reference = -1.F;
        perexc(m, io, port, dep2.data(), ac2.data(), grid.spcsig.data(), rdx.data(), rdy.data(),
               botlv.data());
        perexc_(&reference, dep2.data(), ac2.data(), grid.spcsig.data(), rdx.data(), rdy.data(),
                botlv.data());
        dell.push_back(port);
        dell_ref.push_back(reference);
    }
    EXPECT_EQ(differential::mismatches<float>(dell, dell_ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
