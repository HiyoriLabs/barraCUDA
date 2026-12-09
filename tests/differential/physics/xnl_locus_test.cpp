// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The loci of M_XNLDATA (mod_xnl4v5.f90) against the reference: Q_CMPLOCUS
// with Q_LOCPOS, Q_POLAR2 and Q_LOC_W1W3, then Q_MODIFY and Q_WEIGHT, for
// pairs k1, k3 of the grid in deep water and at 3 m, with k3 beyond k1 as
// SWAN's grid has them, the reverse that only a direct call reaches, and
// equal wave numbers; each setting of the loci, their points and weights;
// and Q_SYMMETRY, Q_LOC_W1W3 and Q_CHKRES on their own.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::swan {
namespace {

using differential::mismatches;

// A pair k1, k3 of the grid, as Q_MAKEGRID sets it up.
struct Pair {
    int ik1 = 1;
    int ik3 = 1;
    int ia3 = 1;
};

void set_pair(model::Modules& m, const Pair& p) {
    auto& x = m.m_xnldata;
    const float dera = m.m_constants.dera;
    const float kk1 = x.q_k(p.ik1);
    x.krefx = kk1 * math::cos(x.q_ad(x.iaref) * dera);
    x.krefy = kk1 * math::sin(x.q_ad(x.iaref) * dera);
    x.k1x = x.krefx;
    x.k1y = x.krefy;
    const float kk3 = x.q_k(p.ik3);
    x.k3x = kk3 * math::cos(x.q_ad(p.ia3) * dera);
    x.k3y = kk3 * math::sin(x.q_ad(p.ia3) * dera);
    x.ia_k1 = x.iaq1;
    x.ik_k1 = p.ik1;
    x.ia_k3 = p.ia3;
    x.ik_k3 = p.ik3;
}

using Settings = std::function<void(model::MXnldata&)>;

// The step of the chain that the sides run: Q_CMPLOCUS, Q_MODIFY after it,
// or Q_WEIGHT after both.
enum class Step : std::uint8_t { kCmplocus, kModify, kWeight };

void expect_same(const std::string& name, const test::XnlGrid& g, int iquad, const Pair& p,
                 const Settings& settings, Step step) {
    std::array<float, 5> port{};
    std::array<float, 5> reference{};
    test::Case c;
    c.open_units = true;
    c.setup = [&] {
        model::Modules m = test::prepared(g, iquad, 3.F);
        // Messages that Q_MODIFY writes to the error file before Q_ERROR
        // connects it go to fort.70.
        m.m_xnldata.luq_err = 70;
        settings(m.m_xnldata);
        set_pair(m, p);
        fortran::Io io;
        auto& x = m.m_xnldata;
        if (step != Step::kCmplocus) {
            float ka = 0.F;
            float kb = 0.F;
            float km = 0.F;
            float kw = 0.F;
            q_cmplocus(m, io, ka, kb, km, kw, x.crf1);
        }
        if (step == Step::kWeight) {
            q_modify(m, io);
        }
        return m;
    };
    c.reference = [&] {
        switch (step) {
            case Step::kCmplocus:
                __m_xnldata_MOD_q_cmplocus(&reference[0], &reference[1], &reference[2],
                                           &reference[3], &reference[4]);
                break;
            case Step::kModify:
                __m_xnldata_MOD_q_modify();
                break;
            case Step::kWeight:
                __m_xnldata_MOD_q_weight();
                break;
        }
    };
    c.port = [&](model::Modules& m, fortran::Io& io) {
        switch (step) {
            case Step::kCmplocus:
                q_cmplocus(m, io, port[0], port[1], port[2], port[3], port[4]);
                break;
            case Step::kModify:
                q_modify(m, io);
                break;
            case Step::kWeight:
                q_weight(m, io);
                break;
        }
    };
    c.outputs = [&] { return mismatches<float>(port, reference); };
    EXPECT_EQ(test::compare(name, c), "") << name;
}

TEST(XnlLocus, MatchesReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 7, 12, 0.05F, 0.5F);
    const std::vector<std::pair<std::string, Pair>> pairs = {
        {"k3 beyond k1", {.ik1 = 2, .ik3 = 5, .ia3 = 3}},
        {"k3 just beyond k1", {.ik1 = 4, .ik3 = 5, .ia3 = 6}},
        {"k3 opposite", {.ik1 = 1, .ik3 = 7, .ia3 = 7}},
        {"k3 below k1", {.ik1 = 6, .ik3 = 3, .ia3 = 2}},
        {"equal wave numbers", {.ik1 = 3, .ik3 = 3, .ia3 = 4}},
    };
    const std::vector<std::pair<std::string, Settings>> settings = {
        {"defaults", [](model::MXnldata& /*x*/) {}},
        {"output",
         [](model::MXnldata& x) {
             x.iq_test = 2;
             x.iq_prt = 2;
             x.iq_trace = 1;
         }},
        {"locus 1, test output",
         [](model::MXnldata& x) {
             x.iq_locus = 1;
             x.iq_test = 2;
         }},
        {"locus 3, test output",
         [](model::MXnldata& x) {
             x.iq_locus = 3;
             x.iq_test = 2;
         }},
        {"not modified, nearest",
         [](model::MXnldata& x) {
             x.iq_mod = 0;
             x.iq_interp = 2;
         }},
        {"Gauss-Legendre",
         [](model::MXnldata& x) {
             x.iq_gauleg = 8;
             x.iq_qrule = 3;
             x.klocus = 8;
             x.iq_test = 1;
         }},
        {"lumping",
         [](model::MXnldata& x) {
             x.iq_lump = 12;
             x.klocus = 12;
             x.iq_sym = 0;
             x.iq_test = 1;
         }},
        {"Simpson",
         [](model::MXnldata& x) {
             x.iq_nsimp = 20;
             x.iq_qrule = 2;
             x.iq_test = 1;
         }},
    };
    // The other settings with the pairs of SWAN's grid, the reverse and
    // equal wave numbers.
    const std::vector<std::string> some = {"k3 beyond k1", "k3 below k1", "equal wave numbers"};
    for (const int iquad : {1, 3}) {
        for (const auto& [pair_name, pair] : pairs) {
            for (const auto& [setting_name, setting] : settings) {
                if (setting_name != "defaults" && setting_name != "output" &&
                    std::ranges::find(some, pair_name) == some.end()) {
                    continue;
                }
                std::string name = "IQUAD " + std::to_string(iquad);
                name += ", " + pair_name;
                name += ", " + setting_name;
                expect_same(name + ", q_cmplocus", g, iquad, pair, setting, Step::kCmplocus);
                expect_same(name + ", q_modify", g, iquad, pair, setting, Step::kModify);
                expect_same(name + ", q_weight", g, iquad, pair, setting, Step::kWeight);
            }
        }
    }
    // Geometric scaling, in deep water only.
    for (const auto& [pair_name, pair] : pairs) {
        expect_same(
            "geometric scaling, " + pair_name, g, 1, pair,
            [](model::MXnldata& x) {
                x.iq_geom = 1;
                x.iq_test = 2;
            },
            Step::kWeight);
    }
}

TEST(QLocW1w3, MatchesReference) {
    std::mt19937 rng(5501);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(-1.F, 1.F);
    for (const int npts : {2, 3, 10, 30}) {
        const float k1x = unit(rng);
        const float k1y = unit(rng);
        const float k3x = unit(rng);
        const float k3y = unit(rng);
        const auto n = static_cast<std::size_t>(npts);
        std::vector<float> port(5 * n, -1.F);
        std::vector<float> reference = port;
        q_loc_w1w3(k1x, k1y, k3x, k3y, npts, &port[0], &port[n], &port[2 * n], &port[3 * n],
                   &port[4 * n]);
        __m_xnldata_MOD_q_loc_w1w3(&k1x, &k1y, &k3x, &k3y, &npts, &reference[0], &reference[n],
                                   &reference[2 * n], &reference[3 * n], &reference[4 * n]);
        EXPECT_EQ(mismatches<float>(port, reference), "") << npts;
    }
}

TEST(QSymmetry, MatchesReference) {
    std::mt19937 rng(5502);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(-1.F, 1.F);
    for (const int iq_sym : {0, 1}) {
        model::Modules m{};
        m.m_xnldata.iq_sym = iq_sym;
        differential::store(m);
        fortran::Io io;
        constexpr int kLoc = 40;
        const float k1x = unit(rng);
        const float k1y = unit(rng);
        const float k3x = unit(rng);
        const float k3y = unit(rng);
        std::vector<float> k4x(kLoc);
        std::vector<float> k4y(kLoc);
        for (int i = 0; i < kLoc; ++i) {
            k4x[static_cast<std::size_t>(i)] = i == 0 ? k3x : unit(rng);
            k4y[static_cast<std::size_t>(i)] = i == 0 ? k3y : unit(rng);
        }
        std::vector<float> port(kLoc, -1.F);
        std::vector<float> reference = port;
        q_symmetry(m, io, k1x, k1y, k3x, k3y, k4x.data(), k4y.data(), port.data(), kLoc);
        __m_xnldata_MOD_q_symmetry(&k1x, &k1y, &k3x, &k3y, k4x.data(), k4y.data(), reference.data(),
                                   &kLoc);
        EXPECT_EQ(mismatches<float>(port, reference), "") << iq_sym;
        model::Modules after{};
        differential::load(after);
        EXPECT_EQ(differential::differences(m, after), std::vector<std::string>{});
    }
}

// Q_CHKRES, which nothing calls, on resonant and other quadruplets.
TEST(QChkres, MatchesReference) {
    std::mt19937 rng(5503);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(-1.F, 1.F);
    for (const int iq_disp : {1, 2}) {
        model::Modules m{};
        test::set_constants(m);
        m.m_xnldata.iq_disp = iq_disp;
        m.m_xnldata.q_grav = m.swcomm3.grav;
        differential::store(m);
        std::vector<float> port;
        std::vector<float> reference;
        for (int sample = 0; sample < 50; ++sample) {
            const float k1x = unit(rng);
            const float k1y = unit(rng);
            const float k2x = unit(rng);
            const float k2y = unit(rng);
            const float k3x = unit(rng);
            const float k3y = unit(rng);
            const float k4x = sample % 2 == 0 ? (k1x + k2x) - k3x : unit(rng);
            const float k4y = sample % 2 == 0 ? (k1y + k2y) - k3y : unit(rng);
            const float dep = 0.5F + (10.F * (unit(rng) + 1.F));
            std::array<float, 3> p{};
            std::array<float, 3> r{};
            q_chkres(m, k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y, dep, p[0], p[1], p[2]);
            __m_xnldata_MOD_q_chkres(&k1x, &k1y, &k2x, &k2y, &k3x, &k3y, &k4x, &k4y, &dep, &r[0],
                                     &r[1], &r[2]);
            port.insert(port.end(), p.begin(), p.end());
            reference.insert(reference.end(), r.begin(), r.end());
        }
        EXPECT_EQ(mismatches<float>(port, reference), "") << iq_disp;
    }
}

}  // namespace
}  // namespace barracuda::swan
