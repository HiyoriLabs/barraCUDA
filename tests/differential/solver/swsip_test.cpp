// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSIP against the reference: penta-diagonal systems over sectors as SWPSEL
// sets them, whole, empty (and so solved over the whole circle), partial,
// wrapped or single, in the frequencies up to isstop, solved to accuracies
// and iteration limits that let SIP converge, stop it at maxit or before it
// starts (restoring ac2 from ac2old), or ask for less than the machine
// accuracy, with undflw at SWAN's 1E-15, or at 1E-6 or 1E-3, where its floor
// on the accuracy and its test for a zero residual come within reach. Some
// trials raise one bin of the right-hand side into a spectral peak that
// dominates its norm, scale the right-hand side so that the squared residual
// starts on either side of the 1E8 at which SWSIP gives up, set the
// right-hand side (and in half of them ac2) to zero, put a NaN on the
// right-hand side, which ends the iteration as converged, or make the first
// pivot zero, whose infinite inverse fills the factors with infinities and
// NaNs.
//
// iamout is 0 throughout, as what the other values add is output. Each trial
// holds at most one kind of NaN: where NaNs of different sign meet in a
// product, x86 keeps the first operand's, and which operand comes first is
// the compiler's choice, not the source's.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/swsip.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swsip_(float* ac2, float* imatda, float* imatra, float* imatla, float* imatua,
                       float* imat5l, float* imat6u, float* ac2old, const float* reps,
                       const int* maxit, const int* iamout, int* inocnv, const int* iddlow,
                       const int* iddtop, const int* isstop, const int* idcmin, const int* idcmax);

namespace barracuda::swan {
namespace {

constexpr int mdc = 12;
constexpr int msc = 8;
constexpr int mcgrd = 3;
constexpr int kcgrd = 2;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};

// The 0-based offset in a (mdc, msc) array of direction iddum, which may lie
// below 1 or above mdc, at the 0-based frequency is.
std::size_t bin(int iddum, std::size_t is) {
    const int id = ((iddum - 1 + (2 * mdc)) % mdc) + 1;
    return (is * std::size_t{mdc}) + static_cast<std::size_t>(id) - 1;
}

TEST(Swsip, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    // SWPSEL gives 1..mdc for a whole circle, 9..-9 for no directions, and
    // otherwise a sector ending in 1..mdc that starts below 1 if it wraps.
    const std::vector<std::pair<int, int>> sectors = {
        {1, 12}, {3, 8}, {-2, 4}, {9, -9},  {5, 5},  {-9, 1},
        {0, 1},  {4, 6}, {2, 12}, {12, 12}, {1, 11},
    };
    const std::vector<std::pair<int, int>> wide = {{1, 12}, {3, 8}, {-2, 4}, {2, 12},
                                                   {1, 11}, {0, 1}, {9, -9}, {-9, 1}};
    const std::vector<std::pair<int, int>> none = {{9, -9}};
    // SWPSEL makes isstop at least 2.
    const std::vector<int> isstops = {msc, 5, 2};
    // Pairs of reps and maxit.
    const std::vector<std::pair<float, int>> limits = {
        {1.E-4F, 20}, {1.E-6F, 50}, {1.E-4F, 1},   {0.F, 30},
        {1.E-2F, 0},  {1.E-3F, 5},  {1.E-30F, 10}, {1.E-2F, -3},
    };
    // Factors on the right-hand side that start the squared residual on
    // either side of the 1E8 at which SWSIP gives up.
    const std::vector<float> scales = {1.E5F, 3.E3F, 1.E4F, 6.E3F};
    const float nan = std::numeric_limits<float>::quiet_NaN();

    model::Modules m{};
    m.swcomm3.mdc = mdc;
    m.swcomm3.msc = msc;
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.kcgrd(1) = kcgrd;
    fortran::Io io;

    for (int trial = 0; trial < 96; ++trial) {
        m.swcomm4.undflw = trial % 2 == 0 ? 1.E-15F : trial % 8 == 5 ? 1.E-3F : 1.E-6F;
        differential::store(m);
        std::vector<float> ac2(nbins * std::size_t{mcgrd});
        std::vector<float> ac2old(nbins);
        std::vector<float> imatda(nbins);
        std::vector<float> imatra(nbins);
        std::vector<float> imatla(nbins);
        std::vector<float> imatua(nbins);
        std::vector<float> imat5l(nbins);
        std::vector<float> imat6u(nbins);
        for (float& a : ac2) {
            a = unit(rng);
        }
        for (std::size_t i = 0; i < nbins; ++i) {
            ac2old[i] = unit(rng);
            imatda[i] = 1.5F + unit(rng);
            imatla[i] = -0.4F * unit(rng);
            imatua[i] = -0.4F * unit(rng);
            imat5l[i] = -0.3F * unit(rng);
            imat6u[i] = -0.3F * unit(rng);
            imatra[i] = unit(rng) - 0.2F;
        }
        // Every twelfth trial has no directions at any frequency. A sector of
        // one direction keeps the residual from vanishing, as SWSIP counts
        // its bin twice, once without each neighbour, so half the trials
        // draw from a pool without such sectors.
        const int round = trial / 8;
        const int variant = (trial + round) % 4;
        const std::vector<std::pair<int, int>>& pool = trial % 12 == 11               ? none
                                                       : variant == 1 || variant == 2 ? wide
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
        }
        const int isstop = isstops[static_cast<std::size_t>(trial) % isstops.size()];
        const auto [reps, maxit] = limits[static_cast<std::size_t>(round) % limits.size()];

        // The first direction solved at the 0-based frequency is.
        const auto first = [&](std::size_t is) {
            return idcmin[is] <= idcmax[is] ? idcmin[is] : 1;
        };
        switch (trial % 8) {
            case 1:
            case 3: {
                // A spectral peak, at the first direction solved (case 3)
                // or at one that moves through the sector (case 1).
                const auto is = static_cast<std::size_t>(round % isstop);
                const int width = idcmin[is] <= idcmax[is] ? idcmax[is] - idcmin[is] + 1 : mdc;
                const int offset = trial % 8 == 1 ? (1 + round) % width : 0;
                imatra[bin(first(is) + offset, is)] += 100.F;
                break;
            }
            case 4: {
                const float scale = scales[static_cast<std::size_t>(round) % scales.size()];
                for (float& r : imatra) {
                    r *= scale;
                }
                break;
            }
            case 5:
                std::fill(imatra.begin(), imatra.end(), 0.F);
                if (round % 2 == 0) {
                    std::fill(ac2.begin() + static_cast<std::ptrdiff_t>(nbins),
                              ac2.begin() + static_cast<std::ptrdiff_t>(2 * nbins), 0.F);
                }
                break;
            case 6: {
                const auto is = static_cast<std::size_t>(round % isstop);
                const int width = idcmin[is] <= idcmax[is] ? idcmax[is] - idcmin[is] + 1 : mdc;
                imatra[bin(first(is) + (round % width), is)] = nan;
                break;
            }
            case 7:
                imatda[bin(first(0), 0)] = -1.E-15F;
                break;
            default:
                break;
        }

        const int iamout = 0;
        int inocnv = trial;
        std::vector<float> ac2_ref = ac2;
        std::vector<float> imatda_ref = imatda;
        std::vector<float> imatra_ref = imatra;
        std::vector<float> imatla_ref = imatla;
        std::vector<float> imatua_ref = imatua;
        std::vector<float> imat5l_ref = imat5l;
        std::vector<float> imat6u_ref = imat6u;
        std::vector<float> ac2old_ref = ac2old;
        int inocnv_ref = inocnv;

        swsip(m, io, ac2.data(), imatda.data(), imatra.data(), imatla.data(), imatua.data(),
              imat5l.data(), imat6u.data(), ac2old.data(), reps, maxit, iamout, inocnv, iddlow,
              iddtop, isstop, idcmin.data(), idcmax.data());
        swsip_(ac2_ref.data(), imatda_ref.data(), imatra_ref.data(), imatla_ref.data(),
               imatua_ref.data(), imat5l_ref.data(), imat6u_ref.data(), ac2old_ref.data(), &reps,
               &maxit, &iamout, &inocnv_ref, &iddlow, &iddtop, &isstop, idcmin.data(),
               idcmax.data());

        const std::string name = "trial " + std::to_string(trial);
        EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatda, imatda_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatla, imatla_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatua, imatua_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imat5l, imat5l_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imat6u, imat6u_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(ac2old, ac2old_ref), "") << name;
        EXPECT_EQ(inocnv, inocnv_ref) << name;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

}  // namespace
}  // namespace barracuda::swan
