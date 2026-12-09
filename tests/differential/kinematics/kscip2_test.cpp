// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// KSCIP2 against the reference, starting from KSCIP1's wave numbers: no mud,
// mud below the threshold thickness, deep water where mud is ignored, and
// thin to thick layers of light to dense, slightly to very viscous mud. The
// last mud is not physical: only water and mud both of 200 m2/s viscosity
// raise the muddy kd in 1 cm of water past the kd >= 35 guard.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "kinematics/kscip2.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void kscip2_(const int* mmt, const float* sig, const float* d, float* k, float* cg,
                        float* n, float* nd, float* dmw, const float* dm);

namespace barracuda::swan {
namespace {

struct Mud {
    float rhom;
    float viscm;
    float rhow;
    float viscw;
};

TEST(Kscip2, MatchesReference) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto log_uniform = [&](float lo, float hi) {
        return math::pow(10.F, lo + (hi - lo) * unit(rng));
    };

    const int mmt = 36;
    const auto size = static_cast<std::size_t>(mmt);
    std::vector<float> sig(size);
    for (int is = 0; is < mmt; ++is) {
        const float freq =
            0.03F * math::pow(1.F / 0.03F, static_cast<float>(is) / static_cast<float>(mmt - 1));
        sig[static_cast<std::size_t>(is)] = (2.F * 3.1415927F) * freq;
    }

    const std::array<Mud, 4> muds{{{1300.F, 0.0076F, 1025.F, 1.3E-6F},
                                   {1100.F, 1.E-4F, 1025.F, 1.3E-6F},
                                   {1700.F, 0.1F, 1025.F, 1.3E-6F},
                                   {1300.F, 200.F, 1025.F, 200.F}}};
    int guarded = 0;
    for (const Mud& mud : muds) {
        m.swcomm3.pmud(2) = mud.rhom;
        m.swcomm3.pmud(3) = mud.viscm;
        m.swcomm3.pmud(4) = mud.rhow;
        m.swcomm3.pmud(5) = mud.viscw;
        differential::store(m);
        for (int sample = 0; sample < 200; ++sample) {
            float d = log_uniform(-2.F, 3.F);
            if (sample % 10 == 2) {
                d = 0.01F;
            }
            float dm = log_uniform(-4.F, 0.3F);
            if (sample % 10 == 0) {
                dm = 0.F;
            } else if (sample % 10 == 1) {
                dm = 1.E-5F;
            }
            std::vector<float> k(size), cg(size), n(size), nd(size), dmw(size, -1.F);
            kscip1(m, io, mmt, sig.data(), d, k.data(), cg.data(), n.data(), nd.data());
            const std::vector<float> k_in = k;
            std::vector<float> k_ref = k, cg_ref = cg, n_ref = n, nd_ref = nd, dmw_ref = dmw;
            kscip2(m, io, mmt, sig.data(), d, k.data(), cg.data(), n.data(), nd.data(), dmw.data(),
                   dm);
            kscip2_(&mmt, sig.data(), &d, k_ref.data(), cg_ref.data(), n_ref.data(), nd_ref.data(),
                    dmw_ref.data(), &dm);
            EXPECT_EQ(differential::mismatches<float>(k, k_ref), "") << "K at d " << d;
            EXPECT_EQ(differential::mismatches<float>(cg, cg_ref), "") << "CG at d " << d;
            EXPECT_EQ(differential::mismatches<float>(n, n_ref), "") << "N at d " << d;
            EXPECT_EQ(differential::mismatches<float>(nd, nd_ref), "") << "ND at d " << d;
            EXPECT_EQ(differential::mismatches<float>(dmw, dmw_ref), "") << "DMW at d " << d;
            for (std::size_t i = 0; i < size; ++i) {
                if (dm > 1.E-5F && k_in[i] * d < 10.F && k[i] * d >= 35.F) {
                    ++guarded;
                }
            }
        }
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
    EXPECT_GT(guarded, 0) << "no muddy wave number reached the kd >= 35 guard";
}

}  // namespace
}  // namespace barracuda::swan
