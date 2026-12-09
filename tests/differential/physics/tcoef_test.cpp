// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TCOEF against the reference, for every transfer function PTRIAD(10)
// selects, on the frequency triplets FAC3WW passes it: sums and differences
// of frequencies on SWAN's logarithmic grid, with their wave numbers, signs
// flipped as FAC3WW flips them, and the zero products that the SIGN(MAX(...))
// guards protect.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/tcoef.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void tcoef_(const float* w1, const float* w2, const float* w12, const float* k1,
                       const float* k2, const float* k12, const float* dep, float* r, float* s);

namespace barracuda::swan {
namespace {

struct Triplet {
    float w1, w2, w12, k1, k2, k12;
};

float wave_number(model::Modules& m, fortran::Io& io, float sig, float dep) {
    float k = 0.F;
    float cg = 0.F;
    float n = 0.F;
    float nd = 0.F;
    kscip1(m, io, 1, &sig, dep, &k, &cg, &n, &nd);
    return k;
}

TEST(Tcoef, MatchesReference) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    fortran::Io io;

    const int msc = 24;
    std::vector<float> sig;
    sig.reserve(msc);
    for (int is = 0; is < msc; ++is) {
        sig.push_back(0.2F * math::pow(1.16F, static_cast<float>(is)));
    }
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> exponent(-2.F, 3.F);
    std::vector<float> depths = {0.05F, 1000.F};
    for (int i = 0; i < 6; ++i) {
        depths.push_back(math::pow(10.F, exponent(rng)));
    }

    for (const int itrf : {0, 1, 2, 3, 4, 5}) {
        m.swcomm3.ptriad(10) = static_cast<float>(itrf);
        differential::store(m);
        for (const float dep : depths) {
            std::vector<Triplet> triplets = {
                {0.F, sig[3], sig[4], 0.1F, 0.2F, 0.3F},
                {sig[3], sig[1], sig[2], 0.F, 0.2F, 0.3F},
                {sig[5], 0.F, 0.F, wave_number(m, io, sig[5], dep), 0.F, 0.F},
                {sig[5], 0.F, sig[5], wave_number(m, io, sig[5], dep), 0.F,
                 wave_number(m, io, sig[5], dep)},
            };
            for (int is1 = 0; is1 < msc; ++is1) {
                const float k1 = wave_number(m, io, sig[is1], dep);
                for (int is2 = 0; is2 < msc; ++is2) {
                    const float k2 = wave_number(m, io, sig[is2], dep);
                    const float sum = sig[is1] + sig[is2];
                    const float ksum = wave_number(m, io, sum, dep);
                    triplets.push_back({sum, sig[is2], sig[is1], ksum, k2, k1});
                    triplets.push_back({sig[is2], sum, -sig[is1], k2, ksum, -k1});
                    triplets.push_back({sig[is1], sum, -sig[is2], k1, ksum, -k2});
                    if (is2 < is1) {
                        const float diff = sig[is1] - sig[is2];
                        const float kdiff = wave_number(m, io, diff, dep);
                        triplets.push_back({sig[is1], sig[is2], diff, k1, k2, kdiff});
                        triplets.push_back({sig[is2], sig[is1], -diff, k2, k1, -kdiff});
                        triplets.push_back({diff, sig[is1], -sig[is2], kdiff, k1, -k2});
                    }
                }
            }

            std::vector<float> r, s, r_ref, s_ref;
            for (const Triplet& t : triplets) {
                float rp = -7.F;
                float sp = -7.F;
                float rr = -7.F;
                float sr = -7.F;
                tcoef(m, io, t.w1, t.w2, t.w12, t.k1, t.k2, t.k12, dep, rp, sp);
                tcoef_(&t.w1, &t.w2, &t.w12, &t.k1, &t.k2, &t.k12, &dep, &rr, &sr);
                r.push_back(rp);
                s.push_back(sp);
                r_ref.push_back(rr);
                s_ref.push_back(sr);
            }
            EXPECT_EQ(differential::mismatches<float>(r, r_ref), "")
                << "R, ITRF " << itrf << ", depth " << dep;
            EXPECT_EQ(differential::mismatches<float>(s, s_ref), "")
                << "S, ITRF " << itrf << ", depth " << dep;
        }

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty());
    }
}

}  // namespace
}  // namespace barracuda::swan
