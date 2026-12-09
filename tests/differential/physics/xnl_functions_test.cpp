// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The functions of M_XNLDATA (mod_xnl4v5.f90) against the reference:
// X_COSK, X_CPLE, X_FLOCUS, X_JACOBIAN, X_DISPER, X_LOCUS1, X_LOCUS2, XC_HH,
// TANZ, COSZ and XC_WEBB, in deep water and finite depth, on resonant
// quadruplets k1 + k2 = k3 + k4 and on the loci of pairs k1, k3, with the
// cosine clipped to [-1, 1] and the invalid settings that give a defined
// result.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::swan {
namespace {

using differential::mismatches;

float uniform(std::mt19937& rng, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

// A wave number of 0.004 to 4 rad/m, logarithmically distributed.
float wavenumber(std::mt19937& rng) {
    return math::exp(uniform(rng, math::log(0.004F), math::log(4.F)));
}

struct Vector {
    float x = 0.F;
    float y = 0.F;
};

Vector polar(float k, float theta) {
    return {k * math::cos(theta), k * math::sin(theta)};
}

// The results of every function on both sides, in one list each.
struct Results {
    std::vector<float> port;
    std::vector<float> reference;
    std::vector<std::string> names;

    void add(const std::string& name, float p, float r) {
        names.push_back(name);
        port.push_back(p);
        reference.push_back(r);
    }
};

// A sample's module state: the pair k1, k3 of a locus, as Q_LOCPOS sets it
// up, with IQ_DISP 1 or 2, or 3, for which the functions of the locus
// return -1.
void pair_state(model::Modules& m, std::mt19937& rng, int iq_disp) {
    auto& x = m.m_xnldata;
    x.iq_disp = iq_disp;
    x.q_grav = m.swcomm3.grav;
    x.q_depth = math::exp(uniform(rng, math::log(0.5F), math::log(1000.F)));
    const Vector k1 = polar(wavenumber(rng), uniform(rng, -3.2F, 3.2F));
    const Vector k3 = polar(wavenumber(rng), uniform(rng, -3.2F, 3.2F));
    const auto w = [&](const Vector& k) {
        const float km = math::sqrt((k.x * k.x) + (k.y * k.y));
        return math::sqrt((x.q_grav * km) * math::tanh(km * x.q_depth));
    };
    x.q = w(k1) - w(k3);
    x.px = k1.x - k3.x;
    x.py = k1.y - k3.y;
    x.pmag = math::sqrt((x.px * x.px) + (x.py * x.py));
    x.kmidx = 0.5F * x.px;
    x.kmidy = 0.5F * x.py;
}

TEST(XnlFunctions, MatchReference) {
    std::mt19937 rng(5201);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int sample = 0; sample < 300; ++sample) {
        model::Modules m{};
        test::set_constants(m);
        const int iq_disp = sample % 10 == 9 ? 3 : 1 + (sample % 2);
        pair_state(m, rng, iq_disp);
        const auto& x = m.m_xnldata;
        differential::store(m);
        Results r;
        for (int i = 0; i < 8; ++i) {
            const float k = i == 0 ? x.pmag : wavenumber(rng);
            if (iq_disp != 3) {
                r.add("x_cosk", x_cosk(m, k), __m_xnldata_MOD_x_cosk(&k));
            }
            const float d = i == 1 ? 25.F / k : x.q_depth;
            r.add("x_disper", x_disper(m, k, d), __m_xnldata_MOD_x_disper(&k, &d));
            r.add("x_locus1", x_locus1(m, k), __m_xnldata_MOD_x_locus1(&k));
            const float lambda = uniform(rng, -3.F, 3.F);
            r.add("x_locus2", x_locus2(m, lambda), __m_xnldata_MOD_x_locus2(&lambda));
            const Vector k2 = polar(k, uniform(rng, -3.2F, 3.2F));
            r.add("x_flocus", x_flocus(m, k2.x, k2.y), __m_xnldata_MOD_x_flocus(&k2.x, &k2.y));
            const Vector k4{k2.x + x.px, k2.y + x.py};
            r.add("x_jacobian", x_jacobian(m, k2.x, k2.y, k4.x, k4.y),
                  __m_xnldata_MOD_x_jacobian(&k2.x, &k2.y, &k4.x, &k4.y));
        }
        model::Modules after{};
        differential::load(after);
        EXPECT_EQ(differential::differences(m, after), std::vector<std::string>{})
            << "sample " << sample;
        const std::string report = mismatches<float>(r.port, r.reference);
        EXPECT_EQ(report, "") << "sample " << sample << ", IQ_DISP " << iq_disp;
    }
}

// The coupling coefficients of resonant quadruplets, and of quadruplets
// with a zero wave number, for every value of IQ_CPLE with a defined
// result.
TEST(XnlCoupling, MatchesReference) {
    std::mt19937 rng(5202);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const float grav = 9.81F;
    Results r;
    for (int sample = 0; sample < 600; ++sample) {
        const Vector k1 = polar(wavenumber(rng), uniform(rng, -3.2F, 3.2F));
        const Vector k2 =
            sample % 50 == 7 ? Vector{} : polar(wavenumber(rng), uniform(rng, -3.2F, 3.2F));
        const Vector k3 =
            sample % 50 == 13 ? k1 : polar(wavenumber(rng), uniform(rng, -3.2F, 3.2F));
        const Vector k4{(k1.x + k2.x) - k3.x, (k1.y + k2.y) - k3.y};
        const float depth = math::exp(uniform(rng, math::log(0.5F), math::log(1000.F)));
        for (const int iq_cple : {0, 1, 2, 5}) {
            r.add("x_cple " + std::to_string(iq_cple),
                  x_cple(k1.x, k1.y, k2.x, k2.y, k3.x, k3.y, k4.x, k4.y, iq_cple, depth, grav),
                  __m_xnldata_MOD_x_cple(&k1.x, &k1.y, &k2.x, &k2.y, &k3.x, &k3.y, &k4.x, &k4.y,
                                         &iq_cple, &depth, &grav));
        }
        r.add(
            "xc_webb", xc_webb(k1.x, k1.y, k2.x, k2.y, k3.x, k3.y, k4.x, k4.y, grav),
            __m_xnldata_MOD_xc_webb(&k1.x, &k1.y, &k2.x, &k2.y, &k3.x, &k3.y, &k4.x, &k4.y, &grav));
        float z4x = k4.x;
        float z4y = k4.y;
        r.add("xc_hh", xc_hh(k1.x, k1.y, k2.x, k2.y, k3.x, k3.y, k4.x, k4.y, depth),
              __m_xnldata_MOD_xc_hh(&k1.x, &k1.y, &k2.x, &k2.y, &k3.x, &k3.y, &z4x, &z4y, &depth));
    }
    EXPECT_EQ(mismatches<float>(r.port, r.reference), "");
}

TEST(XnlTanzCosz, MatchReference) {
    Results r;
    for (const float x : {-30.F, -21.F, -1.F, 0.F, 0.3F, 5.F, 19.99F, 20.F, 20.01F, 50.F}) {
        float arg = x;
        r.add("tanz", tanz(x), __m_xnldata_MOD_tanz(&arg));
        arg = x;
        r.add("cosz", cosz(x), __m_xnldata_MOD_cosz(&arg));
    }
    EXPECT_EQ(mismatches<float>(r.port, r.reference), "");
}

}  // namespace
}  // namespace barracuda::swan
