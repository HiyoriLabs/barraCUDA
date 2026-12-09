// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBIDW against the reference: JONSWAP spectra with peak periods below,
// inside and above the lookup table's 1-12 s, bottom slopes from flat to
// beyond its 0.5, rising and falling in the mean wave direction, and empty
// spectra (no mean direction).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/swbidw.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swbidw_(float* bip, const float* ac2, const float* spcsig, const float* rdx,
                        const float* rdy, const float* botlv, const float* ecos, const float* esin);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

TEST(Swbidw, MatchesReference) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    // Up to 3 Hz, so that peak periods below 1 s occur.
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, 40, 36, 0.04F, 3.F);
    differential::store(m);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto spectrum =
        static_cast<std::size_t>(m.swcomm3.mdc) * static_cast<std::size_t>(m.swcomm3.msc);
    const int samples = 2000;
    std::vector<float> bip;
    std::vector<float> bip_ref;
    bip.reserve(samples);
    bip_ref.reserve(samples);
    for (int sample = 0; sample < samples; ++sample) {
        const float depth = log_uniform(rng, 0.01F, 100.F);
        const float dx = log_uniform(rng, 10.F, 1000.F);
        const float slope = sample % 7 == 0 ? 0.F : log_uniform(rng, 1.E-5F, 2.F);
        // Only the spectrum at KCGRD(1) is read; the other points stay empty.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd), 0.F);
        if (sample % 50 != 0) {
            physics_test::SeaState s;
            s.hs = log_uniform(rng, 0.05F, 8.F);
            s.fp = log_uniform(rng, 0.05F, 1.8F);
            s.dir = uniform(rng, 0.F, m.swcomm3.pi2);
            const std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
            const auto at = static_cast<std::ptrdiff_t>(spectrum) * (m.swcomm3.kcgrd(1) - 1);
            std::copy(point.begin(), point.end(), ac2.begin() + at);
        }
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

        float port = -1.F;
        float reference = -1.F;
        swbidw(m, io, port, ac2.data(), grid.spcsig.data(), rdx.data(), rdy.data(), botlv.data(),
               grid.ecos(), grid.esin());
        swbidw_(&reference, ac2.data(), grid.spcsig.data(), rdx.data(), rdy.data(), botlv.data(),
                grid.ecos(), grid.esin());
        bip.push_back(port);
        bip_ref.push_back(reference);
    }
    EXPECT_EQ(differential::mismatches<float>(bip, bip_ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

// SWBIDW reads outside its tables, and a device stops, at a bottom slope or a
// peak period of exactly the last node of its table, 0.5 or 12 s, or NaN,
// but not next to them.
TEST(Swbidw, ReadsOutsideItsTablesOnlyAtTheirLastNodes) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(swbidw_outside_tables(0.5F, 8.F));
    EXPECT_TRUE(swbidw_outside_tables(0.1F, 12.F));
    EXPECT_TRUE(swbidw_outside_tables(nan, 8.F));
    EXPECT_TRUE(swbidw_outside_tables(0.1F, nan));
    for (const float slope : {0.F, 0.111F, std::nextafter(0.5F, 0.F), std::nextafter(0.5F, 1.F)}) {
        EXPECT_FALSE(swbidw_outside_tables(slope, 8.F)) << "slope " << slope;
    }
    for (const float period : {0.5F, 8.F, std::nextafter(12.F, 0.F), std::nextafter(12.F, 13.F)}) {
        EXPECT_FALSE(swbidw_outside_tables(0.1F, period)) << "period " << period;
    }
}

}  // namespace
}  // namespace barracuda::swan
