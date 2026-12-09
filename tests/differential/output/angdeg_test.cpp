// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// ANGDEG against the reference, over angles of both signs and several turns,
// signed zeros and extreme magnitudes.

#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "output/angdeg.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" float angdeg_(const float* radian);

namespace barracuda::swan {
namespace {

TEST(Angdeg, MatchesReference) {
    model::Modules m{};
    m.swcomm3.pi = 4.F * math::atan(1.F);
    differential::store(m);
    fortran::Io io;

    const float pi = m.swcomm3.pi;
    std::vector<float> radians = {0.F, -0.F, pi, -pi, 2.F * pi, 1.E-30F, -1.E-30F, 1.E30F};
    std::mt19937 rng(4864);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> angle(-4.F * pi, 4.F * pi);
    for (int i = 0; i < 20000; ++i) {
        radians.push_back(angle(rng));
    }

    std::vector<float> port;
    std::vector<float> ref;
    for (const float radian : radians) {
        port.push_back(angdeg(m, io, radian));
        ref.push_back(angdeg_(&radian));
    }
    EXPECT_EQ(differential::mismatches<float>(port, ref), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
