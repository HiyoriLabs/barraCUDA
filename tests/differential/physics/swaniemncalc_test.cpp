// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMNCALC against the reference: the short-wave components picked from
// spectra of a few dominant components over a background, with pair windows
// of one frequency to several; IWT, ITT and ISS allocated by the routine or
// beforehand and larger; NaNs leading E0, scattered in it or filling it; a
// spectrum without energy; E_TRSH equal to a step of the loop, and a
// component equal to the threshold; NIC equal to NMAX; and the loop skipped,
// NIF keeping its value. The last threshold is at most 9% of the maximum:
// past it SWANIEMNCALC calls MSGERR.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "physics/swaniemncalc.hpp"
#include "support/modules_bridge.hpp"

// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swaniem_MOD_swaniemncalc();

namespace barracuda::swan {
namespace {

constexpr float kTwoPi = 6.2831855F;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

struct Case {
    int mdc = 0;
    int nf = 0;
    int nmax = 0;
    float e_trsh = 0.F;
    float dfiem = 0.F;
    int nif = 0;
    std::vector<float> freq;
    std::vector<float> e0;
    int preallocated = 0;  // the size of IWT, ITT and ISS beforehand, if not 0
};

// Frequencies DF = 2 pi DFIEM apart from a random multiple of DF, as
// SWANIEMMEANWAV sets them, and a spectrum that is 0 everywhere.
Case empty_case(std::mt19937& rng, int mdc, int nf) {
    std::uniform_real_distribution<float> resolution(0.005F, 0.05F);
    std::uniform_real_distribution<float> offset(0.3F, 6.F);
    Case c;
    c.mdc = mdc;
    c.nf = nf;
    c.dfiem = resolution(rng);
    const float df = kTwoPi * c.dfiem;
    c.freq.assign(static_cast<std::size_t>(nf), df * offset(rng));
    for (std::size_t is = 1; is < c.freq.size(); ++is) {
        c.freq[is] = c.freq[is - 1] + df;
    }
    c.e0.assign(static_cast<std::size_t>(mdc) * static_cast<std::size_t>(nf), 0.F);
    return c;
}

// The most pairs that the components above the ninth step of the threshold
// can make: an NMAX of at least this ends the loop by that step, before the
// threshold passes 9% of the maximum and SWANIEMNCALC calls MSGERR.
int pairs_at_ninth_step(const std::vector<float>& e0) {
    float emax = -std::numeric_limits<float>::infinity();
    for (const float e : e0) {
        if (e > emax) {
            emax = e;
        }
    }
    float e_trs = 0.01F;
    for (int step = 1; step < 9; ++step) {
        e_trs = e_trs + 0.01F;
    }
    const float level = e_trs * emax;
    const auto above = static_cast<int>(
        std::count_if(e0.begin(), e0.end(), [level](float e) { return e > level; }));
    return above * above;
}

// Dominant components from 10% of the peak to the peak, one of them at it,
// over a background below 8.5% of it, which the threshold drops step by step.
Case random_case(std::mt19937& rng, int mdc, int nf) {
    std::uniform_real_distribution<float> magnitude(0.01F, 5.F);
    std::uniform_real_distribution<float> share(0.02F, 0.4F);
    std::uniform_real_distribution<float> high(0.1F, 1.F);
    std::uniform_real_distribution<float> low(0.F, 0.085F);
    std::uniform_real_distribution<float> threshold(0.F, 0.09F);
    std::bernoulli_distribution zero(0.1);
    Case c = empty_case(rng, mdc, nf);
    const float peak = magnitude(rng);
    std::bernoulli_distribution dominant(static_cast<double>(share(rng)));
    for (float& e : c.e0) {
        if (dominant(rng)) {
            e = peak * high(rng);
        } else {
            e = zero(rng) ? 0.F : peak * low(rng);
        }
    }
    std::uniform_int_distribution<std::size_t> at(0, c.e0.size() - 1);
    c.e0[at(rng)] = peak;
    std::uniform_int_distribution<int> extra(0, 2 * mdc * nf);
    c.nmax = pairs_at_ninth_step(c.e0) + (zero(rng) ? 0 : extra(rng));
    c.e_trsh = zero(rng) ? 0.F : threshold(rng);
    return c;
}

void compare(const Case& c) {
    model::Modules m{};
    m.swcomm3.mdc = c.mdc;
    m.swcomm3.pi2 = kTwoPi;
    auto& iem = m.swaniem;
    iem.nf = c.nf;
    iem.nmax = c.nmax;
    iem.e_trsh = c.e_trsh;
    iem.dfiem = c.dfiem;
    iem.nif = c.nif;
    iem.nff = -9;
    using fortran::Bounds;
    iem.freq.allocate({Bounds(c.nf)});
    std::copy(c.freq.begin(), c.freq.end(), iem.freq.data());
    iem.e0.allocate({Bounds(c.mdc), Bounds(c.nf)});
    std::copy(c.e0.begin(), c.e0.end(), iem.e0.data());
    if (c.preallocated > 0) {
        iem.iwt.allocate({Bounds(c.preallocated)}, -7);
        iem.itt.allocate({Bounds(c.preallocated)}, -7);
        iem.iss.allocate({Bounds(c.preallocated)}, -7);
    }
    differential::store(m);
    fortran::Io io;

    swaniemncalc(m, io);
    __swaniem_MOD_swaniemncalc();

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", mdc " << c.mdc << " nf " << c.nf
        << " nmax " << c.nmax << " e_trsh " << c.e_trsh;
}

TEST(SwanIemNcalc, Components) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_int_distribution<int> frequencies(1, 30);
    for (int trial = 0; trial < 60; ++trial) {
        compare(random_case(rng, directions(rng), frequencies(rng)));
    }
}

// IWT, ITT and ISS already allocated, and larger than needed: only their
// first elements change.
TEST(SwanIemNcalc, Preallocated) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_int_distribution<int> frequencies(1, 30);
    for (int trial = 0; trial < 20; ++trial) {
        Case c = random_case(rng, directions(rng), frequencies(rng));
        c.preallocated = (c.mdc * c.nf) + 2;
        compare(c);
    }
}

// MAXVAL skips the NaNs before the first number and is not changed by later
// ones; a NaN component is never above the threshold, and without numbers
// the maximum is NaN and no component is.
TEST(SwanIemNcalc, NotANumber) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_int_distribution<int> frequencies(1, 30);
    std::bernoulli_distribution scattered(0.2);
    for (int trial = 0; trial < 24; ++trial) {
        Case c = random_case(rng, directions(rng), frequencies(rng));
        std::uniform_int_distribution<std::size_t> leading(1, (c.e0.size() + 1) / 2);
        switch (trial % 3) {
            case 0:
                std::fill_n(c.e0.begin(), leading(rng), kNan);
                break;
            case 1:
                for (float& e : c.e0) {
                    if (scattered(rng)) {
                        e = kNan;
                    }
                }
                break;
            default:
                std::fill(c.e0.begin(), c.e0.end(), kNan);
                break;
        }
        c.nmax = std::max(c.nmax, pairs_at_ninth_step(c.e0));
        compare(c);
    }
}

// E_TRSH equal to the level after one step to nine, and NMAX above any NIC
// of these sizes: the loop stops at that step, not a step later, and ending
// at a level of 0.1 is no complaint. A component exactly at the threshold of
// the last step is not above it.
TEST(SwanIemNcalc, ThresholdReached) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(4, 36);
    std::uniform_int_distribution<int> frequencies(4, 30);
    for (int trial = 0; trial < 18; ++trial) {
        Case c = random_case(rng, directions(rng), frequencies(rng));
        c.nmax = 999999;
        const int steps = 1 + (trial % 9);
        float last = 0.01F;
        for (int step = 1; step < steps; ++step) {
            last = last + 0.01F;
        }
        c.e_trsh = last + 0.01F;
        const float emax = *std::max_element(c.e0.begin(), c.e0.end());
        const auto below =
            std::find_if(c.e0.begin(), c.e0.end(), [emax](float e) { return e < emax; });
        ASSERT_NE(below, c.e0.end());
        *below = last * emax;
        compare(c);
    }
}

// No energy: the maximum is 0, and so is the threshold, which no component
// is above.
TEST(SwanIemNcalc, NoEnergy) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_int_distribution<int> frequencies(1, 30);
    std::uniform_real_distribution<float> threshold(0.F, 0.09F);
    for (int trial = 0; trial < 4; ++trial) {
        Case c = empty_case(rng, directions(rng), frequencies(rng));
        c.e_trsh = threshold(rng);
        compare(c);
    }
}

// NIC equal to NMAX ends the loop: a single component, two at the same
// frequency, which make no pair, and two at neighbouring frequencies, which
// make one, all at the peak so that no step of the threshold drops them.
TEST(SwanIemNcalc, PairsReached) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(2, 36);
    std::uniform_int_distribution<int> frequencies(2, 30);
    for (int trial = 0; trial < 12; ++trial) {
        Case c = empty_case(rng, directions(rng), frequencies(rng));
        std::uniform_int_distribution<int> direction(1, c.mdc - 1);
        std::uniform_int_distribution<int> frequency(1, c.nf - 1);
        const int id = direction(rng);
        const int is = frequency(rng);
        auto e0 = [&c](int i, int j) -> float& {
            const int k = (i - 1) + (c.mdc * (j - 1));
            return c.e0[static_cast<std::size_t>(k)];
        };
        e0(id, is) = 2.F;
        c.nmax = 0;
        if (trial % 3 == 1) {
            e0(id + 1, is) = 2.F;
        } else if (trial % 3 == 2) {
            e0(id, is + 1) = 2.F;
            c.nmax = 1;
        }
        c.preallocated = trial % 2 == 0 ? 0 : 4;
        compare(c);
    }
}

// NMAX of a million or more and E_TRSH of 1% or less ask nothing: the loop
// never runs, so NIF keeps its value, IWT and ITT get zeros and ISS is empty.
TEST(SwanIemNcalc, Skipped) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> directions(1, 36);
    std::uniform_int_distribution<int> frequencies(1, 30);
    for (int trial = 0; trial < 8; ++trial) {
        Case c = random_case(rng, directions(rng), frequencies(rng));
        c.nmax = trial % 2 == 0 ? 1000000 : 2000000;
        c.e_trsh = trial % 4 < 2 ? 0.01F : 0.F;
        std::uniform_int_distribution<int> nif(0, c.mdc * c.nf);
        c.nif = nif(rng);
        c.preallocated = trial < 4 ? 0 : (c.mdc * c.nf) + 1;
        compare(c);
    }
}

}  // namespace
}  // namespace barracuda::swan
