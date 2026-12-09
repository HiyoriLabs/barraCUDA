// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLMT1 against the reference: directional systems over sectors as SWPSEL
// sets them, whole, empty (and so solved over the whole circle), partial,
// wrapped or single, from one to eleven directions wide, with bins blocked
// in the frequencies up to isstop, over the whole circle or, in some
// trials, only part of it, a NaN top right corner coefficient, and
// pivots that are tiny, zero of either sign, exactly 1E-20 or infinite at
// the first, a middle or the last direction, some followed by an equally
// small sub-diagonal, or NaN in one of the last three directions.
//
// A NaN further up, or in the bottom left corner, would reach ICOLU2, whose
// update negates it at every step. Where two NaNs of different sign then
// meet in a product, x86 keeps the first operand's, and which operand comes
// first is the compiler's choice, not the source's.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/solmt1.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void solmt1_(const int* idcmin, const int* idcmax, float* ac2, float* imatra,
                        float* imatda, float* imatua, float* imatla, const int* isstop,
                        const int* anyblk, const int* iddlow, const int* iddtop);

namespace barracuda::swan {
namespace {

constexpr int mdc = 12;
constexpr int msc = 8;
constexpr int mcgrd = 3;
constexpr int kcgrd = 2;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};

// The direction index 1..mdc of the sector's k-th entry from idcmin.
std::size_t direction(int idcmin, int k) {
    return static_cast<std::size_t>((((idcmin + k) - 1 + (2 * mdc)) % mdc) + 1);
}

TEST(Solmt1, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-4.F, 1.F);
    // SWPSEL gives 1..mdc for a whole circle, 9..-9 for no directions, and
    // otherwise a sector ending in 1..mdc that starts below 1 if it wraps.
    const std::vector<std::pair<int, int>> sectors = {
        {1, 12}, {3, 8}, {-2, 4}, {9, -9},  {5, 5},  {-9, 1},
        {0, 1},  {4, 6}, {2, 12}, {12, 12}, {1, 11},
    };
    // Sectors in part of the circle only, so that blocking over the
    // directions iddlow..iddtop does not come round to iddlow's again.
    const std::vector<std::pair<int, int>> part = {{3, 8}, {4, 6}, {5, 5}, {2, 7}, {3, 3}};
    const std::vector<std::pair<int, int>> wrapped = {{-2, 4}, {0, 1}, {-1, 2}, {1, 3}};
    const std::vector<std::pair<int, int>> none = {{9, -9}};
    const std::vector<int> isstops = {msc, 5, 0};
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> pivots = {
        1.E-21F,          -1.E-21F, 0.F,      -0.F, 1.E-20F, -1.E-20F, 1.0000001E-20F,
        -0.99999994E-20F, 1.E-44F,  -1.E-44F, inf,  -inf,    nan,
    };

    model::Modules m{};
    m.swcomm3.mdc = mdc;
    m.swcomm3.msc = msc;
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.kcgrd(1) = kcgrd;
    differential::store(m);
    fortran::Io io;

    std::size_t next_pivot = 0;
    for (int trial = 0; trial < 48; ++trial) {
        std::vector<float> ac2(nbins * std::size_t{mcgrd});
        std::vector<float> imatra(nbins);
        std::vector<float> imatda(nbins);
        std::vector<float> imatua(nbins);
        std::vector<float> imatla(nbins);
        auto anyblk = std::make_unique<bool[]>(nbins);
        std::vector<int> anyblk_ref(nbins);
        for (float& a : ac2) {
            a = unit(rng);
        }
        for (std::size_t i = 0; i < nbins; ++i) {
            imatda[i] = 1.F + (2.F * unit(rng));
            imatla[i] = -unit(rng);
            imatua[i] = -unit(rng);
            imatra[i] = (unit(rng) - 0.2F) * std::pow(10.F, decade(rng));
            anyblk[i] = unit(rng) < 0.15F;
            anyblk_ref[i] = static_cast<int>(anyblk[i]);
        }
        // Every twelfth trial has no directions at any frequency, and two in
        // twelve have sectors in part of the circle only, one set wrapped.
        const int variant = trial % 12;
        const std::vector<std::pair<int, int>>& pool = variant == 11  ? none
                                                       : variant == 3 ? part
                                                       : variant == 7 ? wrapped
                                                                      : sectors;
        std::vector<int> idcmin(msc);
        std::vector<int> idcmax(msc);
        int iddlow = 9999;
        int iddtop = -9999;
        for (std::size_t is = 0; is < msc; ++is) {
            const auto& [lo, hi] = pool[(is + static_cast<std::size_t>(trial)) % pool.size()];
            idcmin[is] = lo;
            idcmax[is] = hi;
            if (lo <= hi) {
                iddlow = std::min(iddlow, lo);
                iddtop = std::max(iddtop, hi);
            }
            const int first = lo <= hi ? lo : 1;
            const int last = lo <= hi ? hi - lo : mdc - 1;
            // A NaN in the top right corner of a system over the whole
            // circle.
            if (first == 1 && last == mdc - 1 &&
                (is + (3 * static_cast<std::size_t>(trial))) % 4 == 0) {
                imatua[((is + 1) * std::size_t{mdc}) - 1] = nan;
            }
            // A small pivot at the first, a middle or the last direction, or
            // none. A zero sub-diagonal keeps a later pivot as set.
            const int place = static_cast<int>((is + static_cast<std::size_t>(trial)) % 4);
            int k = -1;
            if (place == 1) {
                k = 0;
            } else if (place == 2 && last >= 2) {
                k = last / 2;
            } else if (place == 3) {
                k = last;
            }
            if (k >= 0) {
                const float pivot = pivots[next_pivot % pivots.size()];
                if (std::isnan(pivot)) {
                    k = std::max(k, last - 2);
                }
                const std::size_t bin = (is * std::size_t{mdc}) + direction(first, k) - 1;
                imatda[bin] = pivot;
                imatla[bin] = 0.F;
                // With a sub-diagonal as small as the pivot after it, the
                // pivot's sign shows in the elimination, which a large
                // multiplier would otherwise round away.
                if (k < last && next_pivot % 2 == 1) {
                    const std::size_t after = (is * std::size_t{mdc}) + direction(first, k + 1) - 1;
                    imatla[after] = -1.E-20F * (0.5F + unit(rng));
                }
                ++next_pivot;
            }
        }
        const int isstop = isstops[static_cast<std::size_t>(trial) % isstops.size()];
        std::vector<float> ac2_ref = ac2;
        std::vector<float> imatra_ref = imatra;
        std::vector<float> imatda_ref = imatda;
        std::vector<float> imatua_ref = imatua;
        std::vector<float> imatla_ref = imatla;

        solmt1(m, io, idcmin.data(), idcmax.data(), ac2.data(), imatra.data(), imatda.data(),
               imatua.data(), imatla.data(), isstop, anyblk.get(), iddlow, iddtop);
        solmt1_(idcmin.data(), idcmax.data(), ac2_ref.data(), imatra_ref.data(), imatda_ref.data(),
                imatua_ref.data(), imatla_ref.data(), &isstop, anyblk_ref.data(), &iddlow, &iddtop);

        const std::string name = "trial " + std::to_string(trial);
        EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatda, imatda_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatua, imatua_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatla, imatla_ref), "") << name;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
