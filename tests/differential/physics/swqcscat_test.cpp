// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCSCAT against the reference: the QC scattering of random Wigner
// distributions and transforms of the modulations, at a dry point and at
// depths from 0.5 to 40 m, on wave number grids that cover the spectral
// grid or part of it, with k = 0 on a grid point or not, so that the wave
// numbers fall below, inside and above the frequencies and each convolution
// sum is cut at the grid's edges, and coherent regions of 4 to 12 points;
// over the full circle and a sector.

#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swqcscat.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::swan {
namespace {

TEST(Swqcscat, MatchesReference) {
    std::mt19937 rng(4172);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> points(5, 17);
    std::uniform_int_distribution<int> point(1, 4);
    int dry = 0;
    int scattered = 0;
    for (int sample = 0; sample < 24; ++sample) {
        model::Modules m{};
        fortran::Io io;
        const bool sector = sample % 4 == 3;
        const test::SpectralGrid grid = sector
                                            ? test::sector_grid(m, 16, 18, -50.F, 70.F, 0.05F, 0.6F)
                                            : test::spectral_grid(m, 24, 18, 0.05F, 0.6F);
        auto& c3 = m.swcomm3;
        c3.mcgrd = 4;
        c3.depmin = 0.05F;
        c3.kcgrd(1) = point(rng);
        const float depth = sample % 6 == 5 ? 0.03F : 0.5F * math::pow(80.F, unit(rng));

        const std::vector<float> depths(model::Swcomm3::micmax, depth < 0.1F ? 1.F : depth);
        const test::Dispersion waves = test::dispersion(m, io, grid, depths);
        const float kmax = waves.kwave[static_cast<std::size_t>(grid.msc - 1)];

        // The wave number grid: symmetric about k = 0 with steps of a power
        // of 2, so that k = 0 is on it, or random.
        const int mkxc = points(rng);
        const int mkyc = points(rng);
        if (sample % 2 == 0) {
            const float dk = math::pow(2.F, -static_cast<float>(1 + (sample % 5)));
            const int halfx = mkxc / 2;
            const int halfy = mkyc / 2;
            test::wave_number_grid(m, mkxc, mkyc, -dk * static_cast<float>(halfx),
                                   -dk * static_cast<float>(halfy), dk, dk);
        } else {
            const float span = 1.6F * kmax * (0.5F + unit(rng));
            test::wave_number_grid(m, mkxc, mkyc, -span * unit(rng), -span * unit(rng),
                                   span / static_cast<float>(mkxc - 1),
                                   span / static_cast<float>(mkyc - 1));
        }
        const int ncoz = std::vector<int>{4, 6, 8, 12}[static_cast<std::size_t>(sample % 4)];
        test::coherent_region(m, ncoz, 400.F);

        std::vector<float> dep2 = test::uniform(rng, 4, 1.F, 20.F);
        dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)] = depth;
        const auto bins = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc);
        const auto waves_k = static_cast<std::size_t>(mkxc) * static_cast<std::size_t>(mkyc);
        const auto region = static_cast<std::size_t>(ncoz) * static_cast<std::size_t>(ncoz);
        std::vector<float> w = test::uniform(rng, waves_k, 0.F, 2.F);
        for (float& value : w) {
            if (unit(rng) < 0.2F) {
                value = 0.F;
            }
        }
        const std::vector<float> dwdx = test::uniform(rng, waves_k, -0.01F, 0.01F);
        const std::vector<float> dwdy = test::uniform(rng, waves_k, -0.01F, 0.01F);
        const std::vector<float> sigft =
            test::uniform(rng, region * static_cast<std::size_t>(grid.msc), -0.05F, 0.05F);
        const std::vector<float> cgft =
            test::uniform(rng, region * static_cast<std::size_t>(grid.msc), -0.2F, 0.2F);
        std::vector<std::complex<float>> uxft(region);
        std::vector<std::complex<float>> uyft(region);
        for (std::size_t i = 0; i < region; ++i) {
            uxft[i] = {0.2F * (unit(rng) - 0.5F), 0.2F * (unit(rng) - 0.5F)};
            uyft[i] = {0.2F * (unit(rng) - 0.5F), 0.2F * (unit(rng) - 0.5F)};
        }
        std::vector<float> memqcm = test::uniform(rng, bins * 4, -1.F, 1.F);
        std::vector<float> memqcm_ref = memqcm;

        differential::store(m);
        swqcscat(m, io, memqcm.data(), w.data(), dwdx.data(), dwdy.data(), sigft.data(),
                 cgft.data(), uxft.data(), uyft.data(), dep2.data(), waves.kwave.data(),
                 waves.cgo.data(), grid.spcdir.data(), grid.spcsig.data());
        __swanqcm_MOD_swqcscat(memqcm_ref.data(), w.data(), dwdx.data(), dwdy.data(), sigft.data(),
                               cgft.data(), uxft.data(), uyft.data(), dep2.data(),
                               waves.kwave.data(), waves.cgo.data(), grid.spcdir.data(),
                               grid.spcsig.data());

        const auto where = testing::Message() << "sample " << sample << ", depth " << depth
                                              << ", MKXC " << mkxc << ", MKYC " << mkyc;
        EXPECT_EQ(differential::mismatches<float>(memqcm, memqcm_ref), "") << where;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;

        const auto at = bins * static_cast<std::size_t>(c3.kcgrd(1) - 1);
        bool nonzero = false;
        for (std::size_t i = 0; i < bins; ++i) {
            nonzero = nonzero || memqcm_ref[at + i] != 0.F;
        }
        ++(nonzero ? scattered : dry);
    }
    // The dry points give zero, and most others scatter.
    EXPECT_GE(dry, 4);
    EXPECT_GT(scattered, 15);
}

}  // namespace
}  // namespace barracuda::swan
