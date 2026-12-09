// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMMEANWAV against the reference: the wave heights on rectangular grids
// with land points and calm points, the zeroth moment at its limit and just
// above, and the offshore spectrum of the last boundary point, with HSIBC at
// its limit and just above; the uniform frequencies spanning SPCSIG, from a
// few to some hundreds, with FREQ and E0 allocated by the routine or
// beforehand and larger, all of E0 then scaled. Some point is a boundary
// point: without one SWAN reads its spectrum undefined. ITEST stays 0, below
// the level at which CHGBAS writes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "physics/swaniemmeanwav.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swaniem_MOD_swaniemmeanwav(const float* ac2, const float* hsibc,
                                             const float* spcsig, const int* kgrpnt, float* hs);

namespace barracuda::swan {
namespace {

constexpr float kTwoPi = 6.2831855F;
constexpr float kLimit = 1.E-25F;

struct Case {
    int mxc = 0;
    int myc = 0;
    int mcgrd = 0;
    int msc = 0;
    int mdc = 0;
    float frintf = 0.F;
    float dfiem = 0.F;
    std::vector<int> kgrpnt;
    std::vector<float> spcsig;
    std::vector<float> ac2;
    std::vector<float> hsibc;
    int freq_size = 0;  // the size of FREQ beforehand, if not 0
    int e0_columns = 0;  // the second extent of E0 beforehand, if not 0
    std::vector<float> e0;  // E0 beforehand
};

float spectral_direction(int mdc) {
    return kTwoPi / static_cast<float>(mdc);
}

// Grid points numbered from 2 in random order, land points 1. Spectra with
// a few calm points, of no energy or too little for a wave height, and
// boundary points among the others, one of them at least.
Case random_case(std::mt19937& rng, int mxc, int myc) {
    std::uniform_int_distribution<int> frequencies(2, 30);
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_real_distribution<float> lowest(0.2F, 1.5F);
    std::uniform_real_distribution<float> range(2.F, 10.F);
    std::uniform_real_distribution<float> resolution(0.002F, 0.05F);
    std::uniform_real_distribution<float> action(0.F, 0.01F);
    std::uniform_real_distribution<float> height(0.1F, 3.F);
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    std::bernoulli_distribution land(0.2);
    Case c;
    c.mxc = mxc;
    c.myc = myc;
    c.mcgrd = (mxc * myc) + 1;
    c.msc = frequencies(rng);
    c.mdc = directions(rng);
    c.dfiem = resolution(rng);
    const float sfac = std::exp(std::log(range(rng)) / static_cast<float>(c.msc - 1));
    c.frintf = std::log(sfac);
    c.spcsig.assign(static_cast<std::size_t>(c.msc), lowest(rng));
    for (std::size_t is = 1; is < c.spcsig.size(); ++is) {
        c.spcsig[is] = c.spcsig[is - 1] * sfac;
    }

    std::vector<int> points(static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc));
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i] = static_cast<int>(i) + 2;
    }
    std::shuffle(points.begin(), points.end(), rng);
    c.kgrpnt.resize(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        c.kgrpnt[i] = land(rng) ? 1 : points[i];
    }

    const float calm = uniform(rng) * 0.3F;
    const float boundary = uniform(rng);
    const auto per_point = static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc);
    c.ac2.resize(per_point * static_cast<std::size_t>(c.mcgrd));
    c.hsibc.resize(static_cast<std::size_t>(c.mcgrd));
    for (std::size_t ind = 0; ind < c.hsibc.size(); ++ind) {
        const float kind = uniform(rng);
        float scale = 1.F;
        if (kind < calm / 2.F) {
            scale = 0.F;
        } else if (kind < calm) {
            scale = 1.E-9F;
        }
        for (std::size_t i = 0; i < per_point; ++i) {
            c.ac2[(ind * per_point) + i] = scale * action(rng);
        }
        const float edge = uniform(rng);
        if (uniform(rng) >= boundary) {
            c.hsibc[ind] = 0.F;
        } else if (edge < 0.2F) {
            c.hsibc[ind] = kLimit;
        } else if (edge < 0.4F) {
            c.hsibc[ind] = std::nextafter(kLimit, 1.F);
        } else {
            c.hsibc[ind] = height(rng);
        }
    }
    std::uniform_int_distribution<std::size_t> at(0, c.kgrpnt.size() - 1);
    c.hsibc[static_cast<std::size_t>(c.kgrpnt[at(rng)] - 1)] = height(rng);
    return c;
}

void compare(const Case& c) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mxc = c.mxc;
    c3.myc = c.myc;
    c3.mcgrd = c.mcgrd;
    c3.msc = c.msc;
    c3.mdc = c.mdc;
    c3.frintf = c.frintf;
    c3.ddir = spectral_direction(c.mdc);
    c3.grav = 9.81F;
    c3.pi2 = kTwoPi;
    c3.pwind(17) = 1025.F;
    m.swaniem.dfiem = c.dfiem;
    using fortran::Bounds;
    if (c.freq_size > 0) {
        m.swaniem.freq.allocate({Bounds(c.freq_size)}, -3.F);
    }
    if (c.e0_columns > 0) {
        m.swaniem.e0.allocate({Bounds(c.mdc), Bounds(c.e0_columns)});
        std::copy(c.e0.begin(), c.e0.end(), m.swaniem.e0.data());
    }
    differential::store(m);
    fortran::Io io;

    std::vector<float> hs_port(static_cast<std::size_t>(c.mcgrd), 7.5F);
    std::vector<float> hs_ref = hs_port;
    swaniemmeanwav(m, io, c.ac2.data(), c.hsibc.data(), c.spcsig.data(), c.kgrpnt.data(),
                   hs_port.data());
    __swaniem_MOD_swaniemmeanwav(c.ac2.data(), c.hsibc.data(), c.spcsig.data(), c.kgrpnt.data(),
                                 hs_ref.data());

    const std::string where = "mxc " + std::to_string(c.mxc) + " myc " + std::to_string(c.myc) +
                              " msc " + std::to_string(c.msc) + " mdc " + std::to_string(c.mdc);
    EXPECT_EQ(differential::mismatches<float>(hs_port, hs_ref), "") << "HS, " << where;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", " << where;
}

TEST(SwanIemMeanwav, Grids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 8);
    for (int trial = 0; trial < 40; ++trial) {
        compare(random_case(rng, size(rng), size(rng)));
    }
}

// FREQ, E0 or both allocated beforehand and larger: FREQ keeps its last
// elements, and E0's last columns are scaled with the others.
TEST(SwanIemMeanwav, Preallocated) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 8);
    std::uniform_real_distribution<float> energy(0.F, 1.F);
    for (int trial = 0; trial < 12; ++trial) {
        Case c = random_case(rng, size(rng), size(rng));
        const float df = kTwoPi * c.dfiem;
        const int larger = static_cast<int>((c.spcsig.back() - c.spcsig.front()) / df) + 4;
        if (trial % 3 != 2) {
            c.freq_size = larger;
        }
        if (trial % 3 != 1) {
            c.e0_columns = larger;
            c.e0.resize(static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(larger));
            for (float& e : c.e0) {
                e = energy(rng);
            }
        }
        compare(c);
    }
}

// The action density in one bin that gives a point the zeroth moment M0
// exactly, if one does.
std::optional<float> action_for(float m0, float s, float frintf, float ddir) {
    const auto moment = [&](float a) { return ((a * (s * s)) * frintf) * ddir; };
    float a = m0 / (((s * s) * frintf) * ddir);
    for (int step = 0; step < 64; ++step) {
        const float got = moment(a);
        if (got == m0) {
            return a;
        }
        a = std::nextafter(a, got < m0 ? std::numeric_limits<float>::infinity() : 0.F);
    }
    return std::nullopt;
}

// One point with a zeroth moment of 1E-8 exactly, which gives no wave
// height, and another just above, in one bin each.
TEST(SwanIemMeanwav, HeightLimit) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 8);
    const float limit = 1.E-8F;
    const std::vector<float> moments = {limit, std::nextafter(limit, 1.F)};
    int hits = 0;
    for (int trial = 0; trial < 12; ++trial) {
        Case c = random_case(rng, size(rng), size(rng));
        const auto per_point = static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc);
        std::vector<int> points = c.kgrpnt;
        std::sort(points.begin(), points.end());
        points.erase(std::unique(points.begin(), points.end()), points.end());
        std::shuffle(points.begin(), points.end(), rng);
        std::uniform_int_distribution<int> direction(0, c.mdc - 1);
        for (std::size_t k = 0; k < moments.size() && k < points.size(); ++k) {
            const float m0 = moments[k];
            const auto ind = static_cast<std::size_t>(points[k] - 1);
            const auto first = c.ac2.begin() + static_cast<std::ptrdiff_t>(ind * per_point);
            std::fill(first, first + static_cast<std::ptrdiff_t>(per_point), 0.F);
            for (int is = 0; is < c.msc; ++is) {
                const std::optional<float> a =
                    action_for(m0, c.spcsig[static_cast<std::size_t>(is)], c.frintf,
                               spectral_direction(c.mdc));
                if (a) {
                    const auto id = static_cast<std::size_t>(direction(rng));
                    c.ac2[(ind * per_point) + id +
                          (static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(is))] = *a;
                    ++hits;
                    break;
                }
            }
        }
        compare(c);
    }
    EXPECT_GE(hits, 12);
}

}  // namespace
}  // namespace barracuda::swan
