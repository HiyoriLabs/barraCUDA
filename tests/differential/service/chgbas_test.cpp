// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CHGBAS against the reference: frequency-like bases without a period, with
// the source basis increasing, decreasing or only partly overlapping the
// target, and direction bases with a period of 360 degrees, where source
// cells are shifted by whole periods and may straddle the target's ends.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "service/chgbas.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void chgbas_(const float* x1, const float* x2, const float* period, const float* y1,
                        float* y2, const int* n1, const int* n2, const int* itest,
                        const int* prtest);

namespace barracuda::swan {
namespace {

// n points from first, each step drawn between step/2 and 3*step/2.
std::vector<float> increasing(std::mt19937& rng, int n, float first, float step) {
    std::uniform_real_distribution<float> jitter(0.5F, 1.5F);
    std::vector<float> x(static_cast<std::size_t>(n));
    x[0] = first;
    for (std::size_t i = 1; i < x.size(); ++i) {
        x[i] = x[i - 1] + (step * jitter(rng));
    }
    return x;
}

// A peaked, noisy function of x, with some values zero or too small to count.
std::vector<float> peaked(std::mt19937& rng, const std::vector<float>& x, float peak, float width) {
    std::uniform_real_distribution<float> noise(0.8F, 1.2F);
    std::uniform_int_distribution<int> pick(0, 9);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float z = (x[i] - peak) / width;
        y[i] = math::exp(-(z * z)) * noise(rng);
        if (pick(rng) == 0) {
            y[i] = 0.F;
        } else if (pick(rng) == 0) {
            y[i] = 1.E-21F;
        }
    }
    return y;
}

void expect_match(model::Modules& m, fortran::Io& io, const std::string& name,
                  const std::vector<float>& x1, const std::vector<float>& x2, float period,
                  const std::vector<float>& y1) {
    const int n1 = static_cast<int>(x1.size());
    const int n2 = static_cast<int>(x2.size());
    const int itest = 0;
    const int prtest = m.ocpcomm4.prtest;
    std::vector<float> y2(x2.size(), -1.F);
    std::vector<float> y2_ref(x2.size(), -1.F);
    chgbas(m, io, x1.data(), x2.data(), period, y1.data(), y2.data(), n1, n2, itest, prtest);
    chgbas_(x1.data(), x2.data(), &period, y1.data(), y2_ref.data(), &n1, &n2, &itest, &prtest);
    EXPECT_EQ(differential::mismatches<float>(y2, y2_ref), "") << name;
}

TEST(Chgbas, MatchesReference) {
    model::Modules m{};
    differential::store(m);
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run

    for (int trial = 0; trial < 20; ++trial) {
        // Frequencies: a source grid against target grids that cover it, sit
        // inside it, overlap one end or miss it.
        const std::vector<float> f1 = increasing(rng, 30, 0.04F, 0.03F);
        const std::vector<float> e1 =
            peaked(rng, f1, 0.1F + (0.01F * static_cast<float>(trial)), 0.05F);
        expect_match(m, io, "covering", f1, increasing(rng, 40, 0.03F, 0.025F), 0.F, e1);
        expect_match(m, io, "inside", f1, increasing(rng, 12, 0.2F, 0.02F), -1.F, e1);
        expect_match(m, io, "upper end", f1, increasing(rng, 20, 0.5F, 0.06F), 0.F, e1);
        expect_match(m, io, "lower end", f1, increasing(rng, 20, 0.01F, 0.004F), 0.F, e1);
        expect_match(m, io, "disjoint", f1, increasing(rng, 8, 5.F, 1.F), 0.F, e1);
        expect_match(m, io, "two points", f1, {0.07F, 0.12F}, 0.F, e1);

        // A decreasing source grid, whose cells come out reversed.
        const std::vector<float> f1r(f1.rbegin(), f1.rend());
        expect_match(m, io, "decreasing", f1r, increasing(rng, 40, 0.03F, 0.025F), 0.F, e1);

        // Directions with a period of 360: full circles offset from each
        // other, a source given several periods away, and a target sector.
        const std::vector<float> d1 = increasing(rng, 36, -185.F, 10.F);
        const std::vector<float> s1 = peaked(rng, d1, 30.F * static_cast<float>(trial), 60.F);
        expect_match(m, io, "circle", d1, increasing(rng, 72, 2.5F, 5.F), 360.F, s1);
        std::vector<float> far = d1;
        for (float& d : far) {
            d += 1080.F;
        }
        expect_match(m, io, "far", far, increasing(rng, 24, -10.F, 15.F), 360.F, s1);
        for (float& d : far) {
            d -= 2160.F;
        }
        expect_match(m, io, "far below", far, increasing(rng, 24, -10.F, 15.F), 360.F, s1);
        expect_match(m, io, "sector", d1, increasing(rng, 19, 30.F, 5.F), 360.F, s1);
        expect_match(m, io, "sector at zero", d1, increasing(rng, 13, -30.F, 5.F), 360.F, s1);
        expect_match(m, io, "decreasing circle", std::vector<float>(d1.rbegin(), d1.rend()),
                     increasing(rng, 36, 0.F, 10.F), 360.F, s1);
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
