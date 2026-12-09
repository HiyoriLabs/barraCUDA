// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SURF_ROUGH_ECMWF against the reference, on two spectral grids so the
// 10 Hz tail differs in length. Wind input follows a JONSWAP sea in the
// wind direction, scaled so that the waves carry a chosen share of the
// stress. The cases cover:
// - every wind speed regime of the first-guess drag, and the 12.5 m/s
//   switch between them, through incoming friction velocities of 1.E-10
//   and below;
// - calm and negative winds, where the bisection halves Z0 until the
//   stress ratio is not a number;
// - shares below 1, and above 1, where SWAN takes the square root of a
//   negative number;
// - zero wind input, and RDFSIN = 0 as in runs without ST6 physics;
// - a first guess that is already the root, which skips the bisection.
//
// SWAN's bisection never returns when it narrows to two adjacent floats
// with neither inside its tolerance, so there are no warm starts from the
// routine's own result: that is where this happens (see the port).

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/surf_rough_ecmwf.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

// gfortran's name for the module procedure.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __sdsbabanin_MOD_surf_rough_ecmwf(const float* u, float* ust, const float* s_in,
                                                  const float* spcsig, const float* kwave,
                                                  float* cd);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

void check_grid(int msc, int mdc, float flow, float fhigh) {
    model::Modules m{};
    physics_test::set_constants(m);
    physics_test::set_points(m, 4);
    m.swcomm3.icmax = 3;
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const int samples = 600;
    std::vector<float> ust;
    std::vector<float> ust_ref;
    std::vector<float> cd;
    std::vector<float> cd_ref;
    ust.reserve(samples);
    ust_ref.reserve(samples);
    cd.reserve(samples);
    cd_ref.reserve(samples);
    for (int sample = 0; sample < samples; ++sample) {
        for (int i = 1; i <= 100; ++i) {
            m.swcomm3.rdfsin(i) = sample % 20 == 7 ? 0.F : uniform(rng, 0.3F, 1.F);
        }
        differential::store(m);

        const int kind = sample % 10;
        float u = sample % 2 == 0 ? uniform(rng, 0.F, 12.5F) : uniform(rng, 12.5F, 40.F);
        if (kind == 0 || sample % 30 == 1) {
            u = sample % 20 == 0 ? 0.F : -uniform(rng, 0.F, 1.F);
        }
        if (sample % 40 == 11) {
            u = 12.5F;
        }
        float ust_in = std::abs(u) * uniform(rng, 0.02F, 0.06F);
        if (kind == 0) {
            ust_in = uniform(rng, 0.01F, 0.5F);
        } else if (kind == 1) {
            ust_in = sample % 20 == 1 ? 0.F : 1.E-10F;
        }

        // Wave numbers in column 1 of KWAVE(MSC,ICMAX), the only one read.
        std::vector<float> kwave(static_cast<std::size_t>(msc) * 3);
        const float depth = log_uniform(rng, 0.5F, 500.F);
        float cg = 0.F;
        float n = 0.F;
        float nd = 0.F;
        for (std::size_t is = 0; is < grid.spcsig.size(); ++is) {
            kscip1(m, io, 1, &grid.spcsig[is], depth, &kwave[is], &cg, &n, &nd);
        }
        for (std::size_t i = grid.spcsig.size(); i < kwave.size(); ++i) {
            kwave[i] = uniform(rng, 0.F, 1.F);
        }

        // Wind input: a sea in the wind direction, times cos**2 of the angle
        // to the wind, scaled to carry the chosen share of the stress.
        physics_test::SeaState sea;
        sea.hs = log_uniform(rng, 0.1F, 8.F);
        sea.fp = log_uniform(rng, 0.06F, 0.5F);
        sea.dir = uniform(rng, 0.F, m.swcomm3.pi2);
        std::vector<float> s_in = physics_test::jonswap(m, grid, sea, rng);
        const fortran::ArrayView<float, 2> s(s_in.data(), {mdc, msc});
        const fortran::ArrayView<const float, 2> dir = grid.dir();
        for (int is = 1; is <= msc; ++is) {
            for (int id = 1; id <= mdc; ++id) {
                const float cosine = math::cos(dir(id, 1) - sea.dir);
                const float sig = grid.spcsig[static_cast<std::size_t>(is - 1)];
                s(id, is) = cosine > 0.F ? ((sig * cosine) * cosine) * s(id, is) : 0.F;
            }
        }
        float share = uniform(rng, 0.F, 0.98F);
        if (kind == 2) {
            share = uniform(rng, 1.02F, 3.F);
        } else if (kind == 3 || kind == 4) {
            share = 0.F;
        }
        const double stress = physics_test::wave_stress(m, s_in, grid.spcsig, kwave);
        const double scale =
            stress > 0. ? static_cast<double>(share * 1.28F * ust_in * ust_in) / stress : 0.;
        for (float& value : s_in) {
            value = static_cast<float>(static_cast<double>(value) * scale);
        }

        // With no wind input, a wind speed equal to the profile SWAN computes
        // from the first guess makes X exactly zero.
        if (kind == 4) {
            const float z0 = (0.01F * (ust_in * ust_in)) / 9.81F;
            u = (math::sqrt((9.81F * z0) / 0.01F) * math::log(((10.0F + z0) - z0) / z0)) / 0.4F;
        }

        float port_ust = ust_in;
        float port_cd = -1.F;
        float reference_ust = ust_in;
        float reference_cd = -1.F;
        surf_rough_ecmwf(m, u, port_ust, s_in.data(), grid.spcsig.data(), kwave.data(), port_cd);
        __sdsbabanin_MOD_surf_rough_ecmwf(&u, &reference_ust, s_in.data(), grid.spcsig.data(),
                                          kwave.data(), &reference_cd);
        ust.push_back(port_ust);
        ust_ref.push_back(reference_ust);
        cd.push_back(port_cd);
        cd_ref.push_back(reference_cd);
    }
    EXPECT_EQ(differential::mismatches<float>(ust, ust_ref), "");
    EXPECT_EQ(differential::mismatches<float>(cd, cd_ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(SurfRoughEcmwf, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(24, 18, 0.03F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
