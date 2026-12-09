// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANINTGRATSPC against the reference, for every integrand ITYPE selects
// and two it does not, on four grids: 32 frequencies over the full circle,
// 24 over a sector, and 4 and 3, either side of the fewest that get a tail.
// The bounds lie below, inside, on and above the grid frequencies, and both
// in one bin; above the grid they go up to, and beyond, the 100 rad/s that
// drops the tail's correction. Moments are whole and fractional, the
// weights ECS are ones, as SWAN's output passes them, or direction cosines,
// and the currents are moderate except for a few strong ones, where the
// absolute frequency turns negative. Peaks lie anywhere on the grid, so the
// tail beyond it sometimes dominates.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "physics/swanintgratspc.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" float swanintgratspc_(const float* p, const float* fmin, const float* fmax,
                                 const float* spcsig, const float* theta, const float* wpar,
                                 const float* ecs, const float* uloc, const float* vloc,
                                 const float* acloc, const int* itype);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

void check_grid(int msc, int mdc, float flow, float fhigh, bool full_circle) {
    model::Modules m{};
    physics_test::set_constants(m);
    const physics_test::SpectralGrid grid =
        physics_test::spectral_grid(m, msc, mdc, flow, fhigh, full_circle, 30.F, 120.F);
    const std::vector<float>& spcsig = grid.spcsig;
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto at = [&](int is) { return spcsig[static_cast<std::size_t>(is - 1)]; };
    const auto bin = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };

    const int samples = 600;
    std::vector<float> port;
    std::vector<float> reference;
    port.reserve(samples);
    reference.reserve(samples);
    for (int sample = 0; sample < samples; ++sample) {
        int itype = 1 + sample % 4;
        if (sample % 50 == 7) {
            itype = 0;
        } else if (sample % 50 == 17) {
            itype = 5;
        }
        const float p = sample % 3 == 0 ? static_cast<float>(bin(-1, 2)) : uniform(rng, -2.F, 2.5F);
        m.swcomm3.pwtail(1) = uniform(rng, 3.F, 6.F);
        if (itype == 1 && m.swcomm3.pwtail(1) <= p + 1.F) {
            m.swcomm3.pwtail(1) = (p + 1.F) + uniform(rng, 0.5F, 2.F);
        }
        // Independent of ITYPE, which cycles with period 4, and of the bounds,
        // with period 24.
        const bool rotated = (sample / 48) % 2 == 1;
        const bool cosines = (sample / 24) % 2 == 1;
        m.swcomm1.alcq = rotated ? uniform(rng, -m.swcomm3.pi, m.swcomm3.pi) : 0.F;
        differential::store(m);

        float fmin = 0.F;
        float fmax = 0.F;
        switch ((sample / 4) % 6) {
            case 0:
                fmax = 1000.F;
                break;
            case 1:
                fmin = uniform(rng, 0.F, at(1));
                fmax = sample % 5 == 0 ? 100.F : uniform(rng, at(msc), 100.F);
                break;
            case 2:
                fmin = uniform(rng, at(1), at(msc));
                fmax = uniform(rng, at(1), at(msc));
                if (fmin > fmax) {
                    std::swap(fmin, fmax);
                }
                break;
            case 3: {
                const int is = bin(1, msc - 1);
                fmin = uniform(rng, at(is), at(is + 1));
                fmax = uniform(rng, fmin, at(is + 1));
                break;
            }
            case 4: {
                fmin = at(bin(1, msc));
                fmax = at(bin(1, msc));
                if (fmin > fmax) {
                    std::swap(fmin, fmax);
                }
                break;
            }
            default:
                fmin = uniform(rng, at(1), at(msc));
                fmax = uniform(rng, at(msc), 100.F);
                break;
        }

        // Wave numbers, or group velocities for ITYPE 4.
        std::vector<float> k(static_cast<std::size_t>(msc));
        std::vector<float> cg(k.size());
        std::vector<float> n(k.size());
        std::vector<float> nd(k.size());
        kscip1(m, io, msc, spcsig.data(), log_uniform(rng, 0.5F, 500.F), k.data(), cg.data(),
               n.data(), nd.data());
        const std::vector<float>& wpar = itype == 4 ? cg : k;

        const float current = sample % 25 == 3 ? 4.F : 0.7F;
        const float uloc = uniform(rng, -current, current);
        const float vloc = uniform(rng, -current, current);
        const std::vector<float> ones(static_cast<std::size_t>(mdc), 1.F);
        const float* ecs = cosines ? grid.ecos() : ones.data();

        physics_test::SeaState sea;
        sea.hs = log_uniform(rng, 0.1F, 8.F);
        sea.fp = log_uniform(rng, flow, 0.9F * fhigh);
        sea.dir = uniform(rng, 0.F, m.swcomm3.pi2);
        const std::vector<float> acloc = physics_test::jonswap(m, grid, sea, rng);

        port.push_back(swanintgratspc(m, io, p, fmin, fmax, spcsig.data(), grid.spcdir.data(),
                                      wpar.data(), ecs, uloc, vloc, acloc.data(), itype));
        reference.push_back(swanintgratspc_(&p, &fmin, &fmax, spcsig.data(), grid.spcdir.data(),
                                            wpar.data(), ecs, &uloc, &vloc, acloc.data(), &itype));
    }
    EXPECT_EQ(differential::mismatches<float>(port, reference), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Swanintgratspc, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F, true);
    check_grid(24, 18, 0.03F, 0.5F, false);
    check_grid(4, 12, 0.05F, 0.4F, true);
    check_grid(3, 12, 0.05F, 0.4F, true);
}

}  // namespace
}  // namespace barracuda::swan
