// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FRABRE against the reference, with ratios B = Hrms/Hm on both sides of its
// thresholds 0.2, 0.5 and 1, and with the degenerate inputs that give B = 0.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/frabre.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void frabre_(const float* hm, const float* etot, float* qbloc, const float* kteta);

namespace barracuda::swan {
namespace {

struct Case {
    float hm;
    float etot;
    float kteta;
};

TEST(Frabre, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;

    // Exact thresholds (B = 0.5 and B = 1 with Hm = 1), then Hm <= 0 and
    // ETOT < 0, which both give B = 0.
    std::vector<Case> cases = {{1.F, 0.03125F, 1.F}, {1.F, 0.125F, 1.F}, {1.F, 0.005F, 1.F},
                               {0.F, 1.F, 1.F},      {-2.F, 1.F, 1.F},   {2.F, -1.F, 1.F},
                               {2.F, 0.F, 1.F},      {2.F, 0.F, 2.F}};
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> height(0.01F, 20.F);
    std::uniform_real_distribution<float> ratio(0.F, 1.5F);
    std::uniform_real_distribution<float> partitions(1.F, 3.F);
    for (int i = 0; i < 20000; ++i) {
        const float hm = height(rng);
        const float b = ratio(rng);
        const float kteta = partitions(rng);
        const float hrms = (b * hm) * kteta;
        cases.push_back({hm, (hrms * hrms) / 8.F, kteta * kteta});
    }

    std::vector<float> qb;
    std::vector<float> qb_ref;
    for (const Case& c : cases) {
        float port = -1.F;
        float reference = -1.F;
        frabre(m, io, c.hm, c.etot, port, c.kteta);
        frabre_(&c.hm, &c.etot, &reference, &c.kteta);
        qb.push_back(port);
        qb_ref.push_back(reference);
    }
    EXPECT_EQ(differential::mismatches<float>(qb, qb_ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
