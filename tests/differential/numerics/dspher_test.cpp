// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DSPHER against the reference: the ray turning on a sphere for random
// stencil centres on a grid of latitudes from 80 S to 80 N, with and without
// an offset of the y origin. The turning is at most about 1e-5 rad/s, so
// it is added to no refraction at all, to refraction of the same order and
// to strong refraction, where only the rounding of the sum is seen.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <numbers>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/dspher.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void dspher_(float* cad, const float* cax, const float* cay, const int* anybin,
                        const float* ycgrid, const float* ecos, const float* esin);

namespace barracuda::swan {
namespace {

TEST(Dspher, MatchesReference) {
    constexpr int mdc = 36;
    constexpr int msc = 32;
    constexpr int mxc = 9;
    constexpr int myc = 17;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr float pi = std::numbers::pi_v<float>;

    std::mt19937 rng(1761);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> velocity(-15.F, 15.F);
    std::uniform_real_distribution<float> turning(-1.F, 1.F);
    std::uniform_int_distribution<int> pick_x(1, mxc);
    std::uniform_int_distribution<int> pick_y(1, myc);

    std::vector<float> ycgrid(static_cast<std::size_t>(mxc) * myc);
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            ycgrid[(ix - 1) + (mxc * (iy - 1))] =
                -80.F + (10.F * static_cast<float>(iy - 1)) + (0.37F * static_cast<float>(ix));
        }
    }
    std::vector<float> ecos(mdc);
    std::vector<float> esin(mdc);
    const float ddir = (2.F * pi) / static_cast<float>(mdc);
    for (int id = 1; id <= mdc; ++id) {
        const float dir = (static_cast<float>(id) - 0.5F) * ddir;
        ecos[id - 1] = math::cos(dir);
        esin[id - 1] = math::sin(dir);
    }
    std::array<bool, static_cast<std::size_t>(mdc) * msc> anybin{};
    anybin.fill(true);
    const std::vector<int> anybin_ref(anybin.size(), 1);

    const std::size_t size = static_cast<std::size_t>(mdc) * msc * micmax;
    for (int trial = 0; trial < 40; ++trial) {
        model::Modules m{};
        m.swcomm3.mdc = mdc;
        m.swcomm3.msc = msc;
        m.swcomm3.mxc = mxc;
        m.swcomm3.myc = myc;
        m.swcomm3.degrad = pi / 180.F;
        m.swcomm3.ixcgrd(1) = pick_x(rng);
        m.swcomm3.iycgrd(1) = pick_y(rng);
        m.swcomm2.yoffs = trial % 2 == 0 ? 0.F : 1.25F;
        m.swcomm4.rearth = 2.E7F / pi;
        differential::store(m);
        fortran::Io io;

        std::vector<float> cad(size);
        std::vector<float> cax(size);
        std::vector<float> cay(size);
        const float refraction = trial % 3 == 0 ? 0.F : (trial % 3 == 1 ? 1.E-5F : 0.1F);
        for (std::size_t i = 0; i < size; ++i) {
            cad[i] = refraction * turning(rng);
            cax[i] = velocity(rng);
            cay[i] = velocity(rng);
        }
        std::vector<float> cad_ref = cad;
        dspher(m, io, cad.data(), cax.data(), cay.data(), anybin.data(), ycgrid.data(), ecos.data(),
               esin.data());
        dspher_(cad_ref.data(), cax.data(), cay.data(), anybin_ref.data(), ycgrid.data(),
                ecos.data(), esin.data());
        EXPECT_EQ(differential::mismatches<float>(cad, cad_ref), "") << "trial " << trial;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
