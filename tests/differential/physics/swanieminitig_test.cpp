// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMINITIG against the reference: the infragravity frequencies, uniform
// and logarithmic, with the action densities, the powers of the frequencies
// and the copy in EBIG, on rectangular grids with land points, one row or
// column among them, with SPCSIG, AC2 and SIGPOW allocated beforehand or
// not, and EBIG holding NTF frequencies or more. SWAN interpolates the
// logarithmic ones from the short-wave frequencies FREQ: the test has them
// from the lowest short-wave frequency up, as SWANIEMMEANWAV sets them, and
// from the lowest infragravity frequencies, which cover the new ones. ITEST
// stays 0, below the level at which CHGBAS writes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "physics/swanieminitig.hpp"
#include "support/modules_bridge.hpp"

// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swaniem_MOD_swanieminitig();

namespace barracuda::swan {
namespace {

constexpr float kTwoPi = 6.2831855F;

template <std::size_t Rank>
void fill(fortran::Array<float, Rank>& a, std::mt19937& rng) {
    std::uniform_real_distribution<float> value(0.F, 1.F);
    std::bernoulli_distribution zero(0.1);
    for (fortran::Index n = 0; n < a.size(); ++n) {
        a.data()[n] = zero(rng) ? 0.F : value(rng);
    }
}

// The state after the first COMPUTE: short-wave frequencies from SHIG up,
// with their action densities and powers, the energy EBIG of the NTF
// infragravity frequencies or more, and incoming boundary points.
void random_state(model::Modules& m, std::mt19937& rng, bool sflog) {
    using fortran::Bounds;
    std::uniform_int_distribution<int> size(1, 8);
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_int_distribution<int> frequencies(2, 40);
    std::uniform_int_distribution<int> extra(0, 3);
    std::uniform_int_distribution<int> boundary(1, 50);
    std::uniform_real_distribution<float> resolution(0.0005F, 0.005F);
    std::uniform_real_distribution<float> ratio(1.5F, 30.F);
    std::uniform_real_distribution<float> spacing(0.05F, 0.2F);
    std::uniform_real_distribution<float> offset(0.5F, 1.5F);
    std::bernoulli_distribution land(0.2);
    std::bernoulli_distribution half(0.5);

    auto& c3 = m.swcomm3;
    c3.mxc = size(rng);
    c3.myc = size(rng);
    c3.mcgrd = (c3.mxc * c3.myc) + 1;
    c3.mdc = directions(rng);
    c3.ddir = kTwoPi / static_cast<float>(c3.mdc);
    c3.pi2 = kTwoPi;
    c3.msc = frequencies(rng);
    c3.frintf = spacing(rng);
    c3.frinth = std::sqrt(std::exp(c3.frintf));

    auto& iem = m.swaniem;
    iem.sflog = sflog;
    iem.dfiem = resolution(rng);
    iem.ntf = sflog ? frequencies(rng) : std::uniform_int_distribution<int>(1, 40)(rng);
    const float df = kTwoPi * iem.dfiem;
    const float shig = df * ratio(rng);

    // Grid points numbered from 2 in random order, land points 1.
    auto& kgrpnt = m.m_genarr.kgrpnt;
    kgrpnt.allocate({Bounds(c3.mxc), Bounds(c3.myc)});
    std::vector<int> points(static_cast<std::size_t>(kgrpnt.size()));
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i] = static_cast<int>(i) + 2;
    }
    std::shuffle(points.begin(), points.end(), rng);
    for (std::size_t i = 0; i < points.size(); ++i) {
        kgrpnt.data()[i] = land(rng) ? 1 : points[i];
    }

    if (sflog || half(rng)) {
        auto& spcsig = m.m_genarr.spcsig;
        spcsig.allocate({Bounds(c3.msc)});
        spcsig(1) = shig;
        for (int is = 2; is <= c3.msc; ++is) {
            spcsig(is) = spcsig(is - 1) * std::exp(c3.frintf);
        }
    }
    if (half(rng)) {
        m.m_genarr.ac2.allocate({Bounds(c3.mdc), Bounds(c3.msc), Bounds(c3.mcgrd)});
        fill(m.m_genarr.ac2, rng);
    }
    if (half(rng)) {
        m.m_wcap.sigpow.allocate({Bounds(c3.msc), Bounds(6)});
        fill(m.m_wcap.sigpow, rng);
    }

    iem.ebig.allocate({Bounds(c3.mdc), Bounds(iem.ntf + extra(rng)), Bounds(c3.mcgrd)});
    fill(iem.ebig, rng);

    const int nf = iem.ntf + extra(rng);
    iem.nf = nf;
    iem.freq.allocate({Bounds(nf)});
    iem.freq(1) = half(rng) ? shig : df * offset(rng);
    for (int is = 2; is <= nf; ++is) {
        iem.freq(is) = iem.freq(is - 1) + df;
    }

    m.swcomm2.nbgrpt = boundary(rng);
    m.m_parall.nbggl = boundary(rng);
}

void compare(model::Modules& m) {
    const std::string where =
        "mxc " + std::to_string(m.swcomm3.mxc) + " myc " + std::to_string(m.swcomm3.myc) + " mdc " +
        std::to_string(m.swcomm3.mdc) + " msc " + std::to_string(m.swcomm3.msc) + " ntf " +
        std::to_string(m.swaniem.ntf);
    differential::store(m);
    fortran::Io io;

    swanieminitig(m, io);
    __swaniem_MOD_swanieminitig();

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", " << where;
}

TEST(SwanIemInitig, Uniform) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int trial = 0; trial < 30; ++trial) {
        model::Modules m{};
        random_state(m, rng, false);
        compare(m);
    }
}

TEST(SwanIemInitig, Logarithmic) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int trial = 0; trial < 30; ++trial) {
        model::Modules m{};
        random_state(m, rng, true);
        compare(m);
    }
}

}  // namespace
}  // namespace barracuda::swan
