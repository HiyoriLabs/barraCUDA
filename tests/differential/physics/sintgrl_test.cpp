// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINTGRL against the reference, for each breaker formulation SWAN sets
// (ISURF 0 to 4, 6 and 7, each with IDISRF 0 and 1) and each biphase IBIPH
// 0 to 3, with and without triads, on each sweep at points that are and are
// not the first of the sweep, with MODGAM, ACUPDA and IQCM each on and off.
// Spectra are empty, JONSWAP alone or with a wind sea, tiny (the energy about
// the 1E-20 below which Hs stays 0), negative, or of mixed sign so that each
// moment takes either sign; some carry negative and negative-zero densities.
// Depths, from dry through 0 to 1000 m, and the breaker parameter PSURF(2)
// often put the energy above the maximum SWAN allows, and in some samples
// exactly at it. On one of the three grids, from 0.2 Hz, every kd exceeds the
// 30 SWAN caps it at in deep water.
// M_WCAP, BPHTMP, GAMBR, BIPHAS and the other per-point arrays start random,
// since SINTGRL keeps them where it does not set them. Some samples have a
// wave number or PTRIAD(9) of NaN, which tells the operand order of the MIN
// that reads it, and under ISURF 7 a PSURF(4) of 0, so that BRKPAR returns a
// breaker index of exactly 0. ISURF 7 gets no spectrum without energy, for
// which SWAN's BRKPAR compares undefined values.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "physics/sintgrl.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void sintgrl_(const float* spcdir, const float* kwave, float* ac2, const float* dep2,
                         float* qb_loc, float* ursell, float* biphas, const float* rdx,
                         const float* rdy, float* ac2tot, float* etot, float* abrbot, float* ubot,
                         float* hs, float* qb, float* hm, float* kmespc, float* smebrk,
                         float* kteta, float* tmbot, const float* botlv, float* gambr,
                         const int* swpdir, float* urmstop, const int* iddlow, const int* iddtop);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

int uniform_int(std::mt19937& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

// The arguments SINTGRL only reads.
struct Inputs {
    std::vector<float> kwave;
    std::vector<float> dep2;
    std::vector<float> rdx;
    std::vector<float> rdy;
    std::vector<float> botlv;
    int swpdir = 1;
};

// The arguments SINTGRL writes, as they go in and as one side's call leaves
// them.
struct Outputs {
    std::vector<float> ac2;
    std::vector<float> ursell;
    std::vector<float> biphas;
    std::vector<float> ubot;
    std::vector<float> qb;
    std::vector<float> tmbot;
    std::vector<float> gambr;
    std::vector<float> urmstop;
    float qb_loc = -9.F;
    float ac2tot = -9.F;
    float etot = -9.F;
    float abrbot = -9.F;
    float hs = -9.F;
    float hm = -9.F;
    float kmespc = -9.F;
    float smebrk = -9.F;
    float kteta = -9.F;

    [[nodiscard]] std::vector<std::pair<std::string, std::span<const float>>> named() const {
        return {{"AC2", ac2},
                {"URSELL", ursell},
                {"BIPHAS", biphas},
                {"UBOT", ubot},
                {"QB", qb},
                {"TMBOT", tmbot},
                {"GAMBR", gambr},
                {"URMSTOP", urmstop},
                {"QB_LOC", {&qb_loc, 1}},
                {"AC2TOT", {&ac2tot, 1}},
                {"ETOT", {&etot, 1}},
                {"ABRBOT", {&abrbot, 1}},
                {"HS", {&hs, 1}},
                {"HM", {&hm, 1}},
                {"KMESPC", {&kmespc, 1}},
                {"SMEBRK", {&smebrk, 1}},
                {"KTETA", {&kteta, 1}}};
    }
};

struct Results {
    // Each output's values over the samples, from the port and the reference.
    std::map<std::string, std::pair<std::vector<float>, std::vector<float>>> values;
    std::string module_difference;
    int ties = 0;
};

constexpr int kIddlow = 1;

void call_port(model::Modules& m, fortran::Io& io, const physics_test::SpectralGrid& grid,
               const Inputs& in, Outputs& out) {
    // The port keeps only the point's element of URMSTOP; the comparison of
    // the whole array shows that the reference sets no other.
    float& urmstop = out.urmstop[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)];
    sintgrl(m, io, grid.spcdir.data(), in.kwave.data(), out.ac2.data(), in.dep2.data(), out.qb_loc,
            out.ursell.data(), out.biphas.data(), in.rdx.data(), in.rdy.data(), out.ac2tot,
            out.etot, out.abrbot, out.ubot.data(), out.hs, out.qb.data(), out.hm, out.kmespc,
            out.smebrk, out.kteta, out.tmbot.data(), in.botlv.data(), out.gambr.data(), in.swpdir,
            urmstop, kIddlow, m.swcomm3.mdc);
}

void call_reference(const model::Modules& m, const physics_test::SpectralGrid& grid,
                    const Inputs& in, Outputs& out) {
    const int iddtop = m.swcomm3.mdc;
    sintgrl_(grid.spcdir.data(), in.kwave.data(), out.ac2.data(), in.dep2.data(), &out.qb_loc,
             out.ursell.data(), out.biphas.data(), in.rdx.data(), in.rdy.data(), &out.ac2tot,
             &out.etot, &out.abrbot, out.ubot.data(), &out.hs, out.qb.data(), &out.hm, &out.kmespc,
             &out.smebrk, &out.kteta, out.tmbot.data(), in.botlv.data(), out.gambr.data(),
             &in.swpdir, out.urmstop.data(), &kIddlow, &iddtop);
}

enum class Shape : std::uint8_t { kEmpty, kSwell, kBimodal, kTiny, kNegative, kMixed };

// The action densities at the point, of the given shape.
std::vector<float> spectrum(const model::Modules& m, const physics_test::SpectralGrid& grid,
                            Shape shape, std::mt19937& rng) {
    const model::Swcomm3& c = m.swcomm3;
    std::vector<float> point(static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc),
                             0.F);
    if (shape == Shape::kEmpty) {
        return point;
    }
    physics_test::SeaState s;
    // Energies from 6E-26 to 6E-20, about the 1E-20 below which Hs stays 0.
    s.hs = shape == Shape::kTiny ? log_uniform(rng, 1.E-12F, 1.E-9F) : log_uniform(rng, 0.05F, 8.F);
    s.fp = log_uniform(rng, 0.05F, 0.5F);
    s.dir = uniform(rng, 0.F, c.pi2);
    s.spread = log_uniform(rng, 1.F, 40.F);
    point = physics_test::jonswap(m, grid, s, rng);
    if (shape == Shape::kBimodal || shape == Shape::kMixed) {
        physics_test::SeaState other = s;
        other.hs = s.hs * uniform(rng, 0.3F, 1.5F);
        other.fp = s.fp * log_uniform(rng, 0.3F, 3.F);
        other.dir = uniform(rng, 0.F, c.pi2);
        const std::vector<float> second = physics_test::jonswap(m, grid, other, rng);
        const float sign = shape == Shape::kMixed ? -1.F : 1.F;
        for (std::size_t i = 0; i < point.size(); ++i) {
            point[i] = point[i] + sign * second[i];
        }
    } else if (shape == Shape::kNegative) {
        for (float& value : point) {
            value = -value;
        }
    }
    return point;
}

// Some negative and negative-zero densities.
void sprinkle(std::vector<float>& point, std::mt19937& rng) {
    const int last = static_cast<int>(point.size()) - 1;
    for (int n = 0; n < 3; ++n) {
        point.at(static_cast<std::size_t>(uniform_int(rng, 0, last))) = -0.F;
        float& value = point.at(static_cast<std::size_t>(uniform_int(rng, 0, last)));
        value = -0.5F * std::abs(value);
    }
}

// A depth near d at which EMAX = 0.25*(p*d)**2 is exactly etot, with p
// PSURF(2) or a value a few ulps above it; 0 if there is none.
float tie_depth(float& p, float etot) {
    for (int dp = 0; dp < 8; ++dp) {
        float d = std::nextafter((2.F * std::sqrt(etot)) / p, 0.F);
        for (int n = 0; n < 16; ++n) {
            d = std::nextafter(d, 0.F);
        }
        for (int dd = 0; dd < 40; ++dd) {
            const float pd = p * d;
            if (0.25F * (pd * pd) == etot) {
                return d;
            }
            d = std::nextafter(d, 2.F * d);
        }
        p = std::nextafter(p, 2.F);
    }
    return 0.F;
}

void check_grid(int msc, int mdc, float flow, float fhigh, Results& r) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    m.m_snl3.bphtmp.allocate({mcgrd});
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    model::Swcomm3& c = m.swcomm3;
    model::MWcap& w = m.m_wcap;
    const auto size = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    const auto k1 = static_cast<std::size_t>(c.kcgrd(1) - 1);
    constexpr std::array<int, 7> kIsurfs{0, 1, 2, 3, 4, 6, 7};

    for (int sample = 0; sample < 1400; ++sample) {
        c.isurf = kIsurfs.at(static_cast<std::size_t>(sample) % kIsurfs.size());
        c.idisrf = (sample / 7) % 2;
        c.itriad = (sample / 14) % 3 == 0 ? 0 : uniform_int(rng, 1, 5);
        c.ibiph = uniform_int(rng, 0, 3);
        c.acupda = sample % 5 != 0;
        c.iqcm = sample % 11 == 3 ? 1 : 0;
        c.modgam = uniform(rng, 0.F, 1.F) < 0.5F;
        // Mostly the ranges SWAN's defaults sit in, sometimes negative.
        const bool wide = sample % 6 == 0;
        for (int i = 1; i <= model::Swcomm3::msurf; ++i) {
            c.psurf(i) = uniform(rng, wide ? -0.5F : 0.F, 1.5F);
        }
        c.psurf(8) = log_uniform(rng, 1.E-4F, 0.1F);
        c.psurf(15) = log_uniform(rng, 5.F, 90.F);
        if (c.isurf == 7 && sample % 3 == 0) {
            // A breaker index of exactly 0 from BRKPAR, at the edge of
            // SINTGRL's test for a negative one.
            c.psurf(4) = 0.F;
        }
        c.ptriad(4) = log_uniform(rng, 1.E-3F, 1.F);
        c.ptriad(9) = log_uniform(rng, 1.E-4F, 1.E4F);
        if (sample % 29 == 11) {
            // Tells the order of MIN(1,DELL/PTRIAD(9)) for IBIPH 2.
            c.ptriad(9) = std::numeric_limits<float>::quiet_NaN();
        }
        for (int i = 1; i <= 10; ++i) {
            c.pwtail(i) = log_uniform(rng, 0.05F, 2.F);
        }

        // The sweep and the point's place on the grid.
        Inputs in;
        in.swpdir = uniform_int(rng, 1, 4);
        c.mxc = uniform_int(rng, 1, 4);
        c.myc = c.mxc + 1;
        c.ixcgrd(1) = uniform(rng, 0.F, 1.F) < 0.5F ? 1 : uniform_int(rng, 1, c.mxc);
        c.iycgrd(1) = uniform(rng, 0.F, 1.F) < 0.5F ? 1 : uniform_int(rng, 1, c.myc);

        // What SINTGRL keeps where it does not set it.
        for (float* value : {&w.actot, &w.edrktot, &w.ektot, &w.etot1, &w.etot2, &w.etot4,
                             &w.km_wam, &w.km01, &w.sigm_wam, &w.sigm_10, &w.sigm01}) {
            *value = log_uniform(rng, 0.01F, 10.F);
        }
        Outputs start;
        start.ac2.assign(size * static_cast<std::size_t>(mcgrd), 0.F);
        for (std::vector<float>* array : {&start.ursell, &start.biphas, &start.ubot, &start.qb,
                                          &start.tmbot, &start.gambr, &start.urmstop}) {
            array->resize(static_cast<std::size_t>(mcgrd));
            for (float& value : *array) {
                value = uniform(rng, -1.5F, 1.5F);
            }
        }
        if (sample % 4 == 0) {
            start.biphas[k1] = 0.F;
        }
        for (float& value :
             std::span<float>(m.m_snl3.bphtmp.data(), static_cast<std::size_t>(mcgrd))) {
            value = uniform(rng, -2.F, 2.F);
        }
        // Used when BRKPAR is not called.
        start.kteta = uniform(rng, 0.5F, 3.F);

        auto shape = static_cast<Shape>(uniform_int(rng, 0, 5));
        if (c.isurf == 7 && shape != Shape::kSwell && shape != Shape::kBimodal &&
            shape != Shape::kTiny) {
            shape = Shape::kSwell;
        }
        std::vector<float> point = spectrum(m, grid, shape, rng);
        const bool tie = sample % 10 == 9 && c.isurf >= 1 &&
                         (shape == Shape::kSwell || shape == Shape::kBimodal);
        if (tie || ((shape == Shape::kSwell || shape == Shape::kBimodal) && sample % 3 == 0)) {
            sprinkle(point, rng);
        }
        std::copy(point.begin(), point.end(),
                  start.ac2.begin() + static_cast<std::ptrdiff_t>(size * k1));

        const float depth = log_uniform(rng, 0.01F, 1000.F);
        in.dep2.resize(static_cast<std::size_t>(mcgrd));
        for (float& value : in.dep2) {
            value = depth * uniform(rng, 0.9F, 1.1F);
        }
        if (sample % 13 == 5) {
            in.dep2[k1] = -uniform(rng, 0.01F, 2.F);
        } else if (sample % 13 == 8 && c.isurf != 7) {
            // No energy allowed, nor wave numbers by depth.
            in.dep2[k1] = 0.F;
        }
        const float dx = log_uniform(rng, 10.F, 1000.F);
        const float slope = sample % 9 == 0 ? 0.F : log_uniform(rng, 1.E-5F, 1.F);
        in.botlv.resize(static_cast<std::size_t>(mcgrd));
        for (float& level : in.botlv) {
            level = depth + (slope * dx) * uniform(rng, -1.F, 1.F);
        }
        in.rdx.resize(model::Swcomm3::micmax);
        in.rdy.resize(model::Swcomm3::micmax);
        for (std::size_t k = 0; k < in.rdx.size(); ++k) {
            in.rdx[k] = uniform(rng, -1.F, 1.F) / dx;
            in.rdy[k] = uniform(rng, -1.F, 1.F) / dx;
        }
        // KWAVE(MSC,MICMAX): wave numbers at the point, then other points'.
        in.kwave.resize(static_cast<std::size_t>(msc) * model::Swcomm3::micmax);
        std::vector<float> cg(static_cast<std::size_t>(msc));
        std::vector<float> n(cg.size());
        std::vector<float> nd(cg.size());
        kscip1(m, io, msc, grid.spcsig.data(), depth, in.kwave.data(), cg.data(), n.data(),
               nd.data());
        for (std::size_t i = static_cast<std::size_t>(msc); i < in.kwave.size(); ++i) {
            in.kwave[i] = log_uniform(rng, 1.E-3F, 10.F);
        }
        if (sample % 23 == 7) {
            // A wave number of NaN at the point, which tells the order of
            // MIN(30,KD).
            in.kwave.at(static_cast<std::size_t>((sample / 23) % msc)) =
                std::numeric_limits<float>::quiet_NaN();
        }

        if (tie) {
            // The energy, from a reference call that does not cap it, and a
            // depth at which the cap equals it.
            c.acupda = false;
            differential::store(m);
            Outputs probe = start;
            call_reference(m, grid, in, probe);
            c.acupda = true;
            c.iqcm = 0;
            const float d = tie_depth(c.psurf(2), probe.etot);
            if (d != 0.F) {
                in.dep2[k1] = d;
                ++r.ties;
            }
        }

        differential::store(m);
        Outputs reference = start;
        call_reference(m, grid, in, reference);
        Outputs port = start;
        call_port(m, io, grid, in, port);

        const auto port_values = port.named();
        const auto reference_values = reference.named();
        for (std::size_t i = 0; i < port_values.size(); ++i) {
            auto& [to_port, to_reference] = r.values[port_values[i].first];
            to_port.insert(to_port.end(), port_values[i].second.begin(),
                           port_values[i].second.end());
            to_reference.insert(to_reference.end(), reference_values[i].second.begin(),
                                reference_values[i].second.end());
        }
        model::Modules after{};
        differential::load(after);
        const std::vector<std::string> differences = differential::differences(m, after);
        if (!differences.empty() && r.module_difference.empty()) {
            r.module_difference = "MSC " + std::to_string(msc) + " sample " +
                                  std::to_string(sample) + ": " + differences.front();
        }
    }
}

TEST(Sintgrl, MatchesReference) {
    Results r;
    check_grid(32, 36, 0.04F, 1.F, r);
    check_grid(12, 8, 0.05F, 0.5F, r);
    // From 0.2 Hz, where at depths above about 190 m every kd exceeds 30.
    check_grid(10, 8, 0.2F, 1.F, r);
    for (const auto& [name, values] : r.values) {
        EXPECT_EQ(differential::mismatches<float>(values.first, values.second), "") << name;
    }
    EXPECT_EQ(r.module_difference, "");
    EXPECT_GT(r.ties, 50);
}

}  // namespace
}  // namespace barracuda::swan
