// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINTRP against the reference, on a full circle and on a sector of
// directions: weights at and near both ends, where one spectrum is copied,
// spectra too small to count, and peaks shifted towards each other in
// direction and frequency.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "output/writers.hpp"
#include "service/sintrp.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void sintrp_(const float* w1, const float* w2, const float* fl1, const float* fl2,
                        float* fl, const float* spcdir, const float* spcsig);

namespace barracuda::swan {
namespace {

constexpr float kPi = 3.14159265F;

struct Grid {
    int mdc;
    int msc;
    std::vector<float> spcdir;  // (mdc, 6)
    std::vector<float> spcsig;  // (msc)
};

Grid make_grid(model::Swcomm3& c3, bool fulcir, int mdc, float first_degree, float ddir_degree) {
    constexpr int msc = 24;
    const float slow = 2.F * kPi * 0.04F;
    const float shig = 2.F * kPi * 1.F;
    c3.mdc = mdc;
    c3.msc = msc;
    c3.fulcir = fulcir;
    c3.ddir = ddir_degree * kPi / 180.F;
    c3.frintf = math::log(shig / slow) / static_cast<float>(msc - 1);
    Grid g{mdc, msc, std::vector<float>(static_cast<std::size_t>(mdc) * 6),
           std::vector<float>(static_cast<std::size_t>(msc))};
    const auto ndir = static_cast<std::size_t>(mdc);
    for (std::size_t id = 0; id < ndir; ++id) {
        const float theta = (first_degree + (ddir_degree * static_cast<float>(id))) * kPi / 180.F;
        g.spcdir[id] = theta;
        g.spcdir[ndir + id] = math::cos(theta);
        g.spcdir[(2 * ndir) + id] = math::sin(theta);
    }
    for (int is = 0; is < msc; ++is) {
        g.spcsig[static_cast<std::size_t>(is)] =
            slow * math::exp(c3.frintf * static_cast<float>(is));
    }
    return g;
}

// A JONSWAP-like spectrum peaked at frequency fp (Hz) and direction
// theta (degrees), with noise, scaled by amplitude.
std::vector<float> spectrum(std::mt19937& rng, const Grid& g, float fp, float theta,
                            float amplitude) {
    std::uniform_real_distribution<float> noise(0.9F, 1.1F);
    std::vector<float> fl(static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc));
    const float thetap = theta * kPi / 180.F;
    for (int is = 0; is < g.msc; ++is) {
        const float f = g.spcsig[static_cast<std::size_t>(is)] / (2.F * kPi);
        const float r = fp / f;
        const float shape = math::exp(-1.25F * (r * r) * (r * r)) / ((f * f) * (f * f) * f);
        for (int id = 0; id < g.mdc; ++id) {
            const float c = math::cos(0.5F * (g.spcdir[static_cast<std::size_t>(id)] - thetap));
            const float spread = (c * c) * (c * c);
            fl[(static_cast<std::size_t>(is) * static_cast<std::size_t>(g.mdc)) +
               static_cast<std::size_t>(id)] = amplitude * 1.E-4F * shape * spread * noise(rng);
        }
    }
    return fl;
}

void expect_match(model::Modules& m, fortran::Io& io, const Grid& g, const std::string& name,
                  float w1, const std::vector<float>& fl1, const std::vector<float>& fl2) {
    const float w2 = 1.F - w1;
    std::vector<float> fl(fl1.size(), -1.F);
    std::vector<float> fl_ref(fl1.size(), -1.F);
    sintrp(m, io, w1, w2, fl1.data(), fl2.data(), fl.data(), g.spcdir.data(), g.spcsig.data());
    sintrp_(&w1, &w2, fl1.data(), fl2.data(), fl_ref.data(), g.spcdir.data(), g.spcsig.data());
    EXPECT_EQ(differential::mismatches<float>(fl, fl_ref), "") << name << " w1 " << w1;
}

TEST(Sintrp, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<float> weights = {1.F,  0.995F, 0.99F, 0.9F,   0.75F, 0.5F,
                                        0.3F, 0.1F,   0.01F, 0.009F, 0.F};
    struct Peaks {
        float fp1, theta1, fp2, theta2;
    };
    const std::vector<Peaks> peaks = {
        {0.1F, 0.F, 0.1F, 0.F},      {0.1F, 30.F, 0.15F, 75.F},    {0.2F, 80.F, 0.08F, 50.F},
        {0.12F, 10.F, 0.12F, 170.F}, {0.07F, -100.F, 0.3F, 120.F}, {0.25F, 175.F, 0.1F, -170.F},
        {0.09F, 60.F, 0.11F, 120.F},
    };

    for (const bool fulcir : {true, false}) {
        model::Modules m{};
        const Grid g = fulcir ? make_grid(m.swcomm3, true, 36, 5.F, 10.F)
                              : make_grid(m.swcomm3, false, 15, 20.F, 10.F);
        differential::store(m);
        fortran::Io io;
        const std::string circle = fulcir ? "circle" : "sector";

        for (const Peaks& p : peaks) {
            const std::vector<float> fl1 = spectrum(rng, g, p.fp1, p.theta1, 1.F);
            const std::vector<float> fl2 = spectrum(rng, g, p.fp2, p.theta2, 2.5F);
            for (const float w1 : weights) {
                expect_match(m, io, g, circle + " peaks", w1, fl1, fl2);
            }
        }

        // One spectrum empty or too small to count.
        const std::vector<float> fl = spectrum(rng, g, 0.1F, 45.F, 1.F);
        const std::vector<float> zero(fl.size(), 0.F);
        const std::vector<float> tiny = spectrum(rng, g, 0.1F, 45.F, 1.E-14F);
        for (const float w1 : weights) {
            expect_match(m, io, g, circle + " first empty", w1, zero, fl);
            expect_match(m, io, g, circle + " second empty", w1, fl, zero);
            expect_match(m, io, g, circle + " first tiny", w1, tiny, fl);
            expect_match(m, io, g, circle + " second tiny", w1, fl, tiny);
        }

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << circle;
    }
}

// The test output from ITEST 80 prints the maxima of the spectra, which
// MAX(A1,FL1(ID,IS)) and the others take with the element the source, so a
// NaN last element makes them NaN.
TEST(Sintrp, TestOutputWithANaN) {
    std::mt19937 rng(4634);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    model::Modules m{};
    const Grid g = make_grid(m.swcomm3, true, 36, 5.F, 10.F);
    m.ocpcomm4.itest = 80;
    m.ocpcomm4.prtest = 32;
    m.ocpcomm4.printf = 33;
    m.ocpcomm4.screen = 34;
    std::vector<float> fl1 = spectrum(rng, g, 0.1F, 30.F, 1.F);
    std::vector<float> fl2 = spectrum(rng, g, 0.15F, 75.F, 2.5F);
    for (const bool nan : {false, true}) {
        if (nan) {
            fl1.back() = differential::kNaN;
            fl2.back() = differential::kNaN;
        }
        const float w1 = 0.3F;
        const float w2 = 1.F - w1;
        model::Modules after{};
        const auto written = testing::compare_writers(
            nan ? "nan" : "finite",
            [&] {
                differential::store(m);
                std::vector<float> fl(fl1.size(), -1.F);
                sintrp_(&w1, &w2, fl1.data(), fl2.data(), fl.data(), g.spcdir.data(),
                        g.spcsig.data());
                differential::load(after);
            },
            [&](fortran::Io& io) {
                std::vector<float> fl(fl1.size(), -1.F);
                sintrp(m, io, w1, w2, fl1.data(), fl2.data(), fl.data(), g.spcdir.data(),
                       g.spcsig.data());
            },
            [&] { return testing::joined(differential::differences(m, after)); });
        EXPECT_EQ(written.differences, "") << nan;
        EXPECT_TRUE(written.files.contains("fort.32")) << nan;
    }
}

}  // namespace
}  // namespace barracuda::swan
