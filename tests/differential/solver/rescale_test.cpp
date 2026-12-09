// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// RESCALE against the reference: sectors that are whole, partial, wrapped
// past either end, single or empty, holding densities that are all
// positive, partly negative, mostly negative, all negative, too small to
// count, cancelling exactly, signed zeros or NaN.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/rescale.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void rescale_(float* ac2, const int* isstop, const int* idcmin, const int* idcmax,
                         int* nrscal);

namespace barracuda::swan {
namespace {

constexpr int mdc = 12;
constexpr int msc = 9;
constexpr int mcgrd = 3;
constexpr int kcgrd = 2;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};

// What a frequency's sector holds.
enum class Fill : std::uint8_t {
    kPositive,
    kSomeNegative,
    kMostlyNegative,
    kAllNegative,
    kTiny,
    kCancel,
    kZeros,
    kNan,
};

float value(std::mt19937& rng, Fill fill, int k) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-3.F, 1.F);
    const float magnitude = unit(rng) * std::pow(10.F, decade(rng));
    switch (fill) {
        case Fill::kPositive:
            return magnitude;
        case Fill::kSomeNegative:
            return k % 4 == 1 ? -0.1F * magnitude : magnitude;
        case Fill::kMostlyNegative:
            return k % 4 == 1 ? 0.1F * magnitude : -magnitude;
        case Fill::kAllNegative:
            return -magnitude;
        case Fill::kTiny:
            return k % 3 == 1 ? -1.E-18F * magnitude : 1.E-17F * magnitude;
        case Fill::kCancel:
            return k % 2 == 0 ? 0.5F : -0.5F;
        case Fill::kZeros:
            return k % 2 == 0 ? -0.F : (k % 3 == 0 ? -magnitude : 0.F);
        case Fill::kNan:
            return k == 2 ? std::numeric_limits<float>::quiet_NaN() : -magnitude;
    }
    return 0.F;
}

TEST(Rescale, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<std::pair<int, int>> sectors = {
        {1, 12}, {3, 8}, {-2, 4}, {9, 15}, {-11, 0}, {5, 5}, {6, 5}, {0, 12}, {1, 24},
    };
    const std::vector<Fill> fills = {
        Fill::kPositive, Fill::kSomeNegative, Fill::kMostlyNegative, Fill::kAllNegative,
        Fill::kTiny,     Fill::kCancel,       Fill::kZeros,          Fill::kNan,
    };

    model::Modules m{};
    m.swcomm3.mdc = mdc;
    m.swcomm3.msc = msc;
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.kcgrd(1) = kcgrd;
    differential::store(m);
    fortran::Io io;

    for (const int isstop : {0, 5, msc}) {
        for (int trial = 0; trial < 30; ++trial) {
            std::vector<int> idcmin(msc);
            std::vector<int> idcmax(msc);
            std::vector<float> ac2(nbins * mcgrd);
            for (float& a : ac2) {
                a = value(rng, Fill::kSomeNegative, 1);
            }
            for (std::size_t is = 0; is < msc; ++is) {
                const auto& [lo, hi] =
                    sectors[(is + static_cast<std::size_t>(trial)) % sectors.size()];
                idcmin[is] = lo;
                idcmax[is] = hi;
                const Fill fill =
                    fills[((is * 3) + static_cast<std::size_t>(trial)) % fills.size()];
                for (int k = 0; k < mdc; ++k) {
                    ac2[(nbins * std::size_t{kcgrd - 1}) + (is * std::size_t{mdc}) +
                        static_cast<std::size_t>(k)] = value(rng, fill, k);
                }
            }
            std::vector<int> nrscal = {7, trial, -3};
            std::vector<float> ac2_ref = ac2;
            std::vector<int> nrscal_ref = nrscal;

            rescale(m, io, ac2.data(), isstop, idcmin.data(), idcmax.data(), nrscal.data());
            rescale_(ac2_ref.data(), &isstop, idcmin.data(), idcmax.data(), nrscal_ref.data());

            const std::string name =
                "isstop " + std::to_string(isstop) + " trial " + std::to_string(trial);
            EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "") << name;
            EXPECT_EQ(differential::mismatches<int>(nrscal, nrscal_ref), "") << name;
        }
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
