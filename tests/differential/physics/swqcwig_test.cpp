// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCWIG and SwanGradWig against the reference.
// - SWQCWIG: the Wigner distribution at the five points of a stencil, wet,
//   dry or outside the grid (KCGRD 1), on wave number grids with k = 0 on a
//   grid point or not that reach below, inside and above the spectral grid,
//   over the full circle and a sector, and its derivatives with the central
//   (PROPSL 2) and upwind (PROPSL 1) differences, and with PROPSL 3, which
//   leaves them as they were.
// - SwanGradWig: the same on an unstructured mesh, at the centre of a ring of
//   triangles, counterclockwise as SWAN's cells are or clockwise, which makes
//   the area of the dual negative, at a boundary vertex, and with a dry
//   vertex in a cell; with the error message in PRINT.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swangradwig.hpp"
#include "physics/swqcwig.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

namespace barracuda::swan {
namespace {

constexpr int kPrintUnit = 54;

// A wave number grid for the waves of a spectral grid at depth: symmetric
// about k = 0 with steps of a power of 2, which put k = 0 on a grid point,
// or random, reaching beyond the highest frequency's wave number.
void wave_numbers(model::Modules& m, const test::SpectralGrid& grid, float depth, int sample,
                  std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> points(5, 15);
    fortran::Io io;
    const std::vector<float> depths(model::Swcomm3::micmax, depth);
    const test::Dispersion waves = test::dispersion(m, io, grid, depths);
    const float kmax = waves.kwave[static_cast<std::size_t>(grid.msc - 1)];
    const int mkxc = points(rng);
    const int mkyc = points(rng);
    if (sample % 2 == 0) {
        const float dk = math::pow(2.F, -static_cast<float>(sample % 4));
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
}

TEST(Swqcwig, MatchesReference) {
    std::mt19937 rng(4173);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int sample = 0; sample < 36; ++sample) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            sample % 3 == 2 ? test::sector_grid(m, 14, 16, 200.F, 330.F, 0.05F, 0.5F)
                            : test::spectral_grid(m, 20, 16, 0.05F, 0.5F);
        auto& c3 = m.swcomm3;
        c3.mcgrd = 8;
        c3.depmin = 0.05F;
        m.swcomm4.propsl = 1 + (sample % 3);
        // The stencil: wet points, a dry one, and in some samples a point
        // outside the grid.
        std::vector<float> dep2 = test::uniform(rng, 8, 0.5F, 30.F);
        dep2[4] = 0.02F;
        for (int ic = 1; ic <= 5; ++ic) {
            c3.kcgrd(ic) = 1 + ic;
        }
        if (sample % 4 == 1) {
            c3.kcgrd(4) = 1;
        }
        if (sample % 5 == 2) {
            c3.kcgrd(1) = 5;  // dry
        }
        wave_numbers(m, grid, dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)], sample, rng);
        const auto& q = m.swanqcm;
        const std::vector<float> ac2 = test::spectra(m, grid, c3.mcgrd, rng);
        const std::vector<float> rdx = test::uniform(rng, 2, -0.02F, 0.02F);
        const std::vector<float> rdy = test::uniform(rng, 2, -0.02F, 0.02F);
        const auto size = static_cast<std::size_t>(q.mkxc) * static_cast<std::size_t>(q.mkyc);
        std::vector<float> w = test::uniform(rng, 5 * size, -1.F, 1.F);
        std::vector<float> dwdx = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> dwdy = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> w_ref = w;
        std::vector<float> dwdx_ref = dwdx;
        std::vector<float> dwdy_ref = dwdy;

        differential::store(m);
        swqcwig(m, io, w.data(), dwdx.data(), dwdy.data(), ac2.data(), dep2.data(), rdx.data(),
                rdy.data(), grid.spcdir.data(), grid.spcsig.data());
        __swanqcm_MOD_swqcwig(w_ref.data(), dwdx_ref.data(), dwdy_ref.data(), ac2.data(),
                              dep2.data(), rdx.data(), rdy.data(), grid.spcdir.data(),
                              grid.spcsig.data());

        const auto where = testing::Message()
                           << "sample " << sample << ", PROPSL " << m.swcomm4.propsl << ", MKXC "
                           << q.mkxc << ", MKYC " << q.mkyc;
        EXPECT_EQ(differential::mismatches<float>(w, w_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(dwdx, dwdx_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(dwdy, dwdy_ref), "") << where;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
    }
}

TEST(Swangradwig, MatchesReference) {
    std::mt19937 rng(4174);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    differential::PrintUnit print(kPrintUnit, "swangradwig_test", "print");
    fortran::Io& io = print.io();
    int messages = 0;
    for (int sample = 0; sample < 24; ++sample) {
        model::Modules m{};
        const test::SpectralGrid grid = sample % 3 == 2
                                            ? test::sector_grid(m, 14, 16, 10.F, 160.F, 0.05F, 0.5F)
                                            : test::spectral_grid(m, 20, 16, 0.05F, 0.5F);
        auto& c3 = m.swcomm3;
        c3.depmin = 0.05F;
        m.ocpcomm4.printf = kPrintUnit;
        m.ocpcomm4.prtest = kPrintUnit;
        m.ocpcomm4.maxerr = 3;
        const bool counterclockwise = sample % 4 != 3;
        const int marker = sample % 6 == 5 ? 1 : 0;
        test::ring_mesh(m, 20.F + 200.F * static_cast<float>(sample % 5), counterclockwise, marker);
        const int nverts = m.swangriddata.nverts;
        std::vector<float> dep2 = test::uniform(rng, static_cast<std::size_t>(nverts), 1.F, 25.F);
        if (sample % 7 == 4) {
            dep2[3] = 0.01F;  // a dry vertex
        }
        wave_numbers(m, grid, dep2[0], sample, rng);
        const auto& q = m.swanqcm;
        const std::vector<float> ac2 = test::spectra(m, grid, nverts, rng);
        const auto size = static_cast<std::size_t>(q.mkxc) * static_cast<std::size_t>(q.mkyc);
        std::vector<float> w = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> dwdx = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> dwdy = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> w_ref = w;
        std::vector<float> dwdx_ref = dwdx;
        std::vector<float> dwdy_ref = dwdy;

        differential::store(m);
        swangradwig(m, io, w.data(), dwdx.data(), dwdy.data(), ac2.data(), dep2.data(),
                    grid.spcdir.data(), grid.spcsig.data());
        __swanqcm_MOD_swangradwig(w_ref.data(), dwdx_ref.data(), dwdy_ref.data(), ac2.data(),
                                  dep2.data(), grid.spcdir.data(), grid.spcsig.data());

        const auto where = testing::Message()
                           << "sample " << sample << (counterclockwise ? "" : ", clockwise")
                           << ", VMARKER " << marker << ", MKXC " << q.mkxc << ", MKYC " << q.mkyc;
        EXPECT_EQ(differential::mismatches<float>(w, w_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(dwdx, dwdx_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(dwdy, dwdy_ref), "") << where;
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << where;
        messages += port_text.empty() ? 0 : 1;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
    }
    // The clockwise rings of wet cells give the message of a negative area.
    EXPECT_GE(messages, 3);
}

}  // namespace
}  // namespace barracuda::swan
