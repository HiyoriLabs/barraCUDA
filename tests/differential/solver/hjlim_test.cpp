// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// HJLIM against the reference: spectra changed by up to a few times the
// limit in both directions, some exactly by the limit, with inactive bins,
// breaking fractions below, at and above PNUMS(28), friction velocities
// below, among and above the fully developed sea's, a NaN friction velocity,
// an infinite limit, a NaN density, and too few frequencies to limit. DT
// carries more digits than a REAL holds.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "fortran/intrinsics.hpp"
#include "model/modules.hpp"
#include "solver/hjlim.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void hjlim_(float* ac2, const float* ac2old, const float* cgo, const float* kwave,
                       const float* spcsig, const int* anybin, int* islmin, int* nflim,
                       const float* qb_loc, const float* ustar);

namespace barracuda::swan {
namespace {

constexpr int mdc = 7;
constexpr int mcgrd = 4;
constexpr int kcgrd = 3;
constexpr std::size_t micmax = model::Swcomm3::micmax;
constexpr float pi2 = 6.2831855F;
constexpr float grav = 9.81F;

TEST(Hjlim, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> change(-2.5F, 2.5F);
    std::uniform_int_distribution<int> count(0, 5);

    for (const int msc : {3, 4, 9}) {
        const std::size_t nmsc = static_cast<std::size_t>(msc);
        const std::size_t nbins = std::size_t{mdc} * nmsc;
        for (const float qb_loc : {0.F, 0.6F, 1.F}) {
            for (int trial = 0; trial < 4; ++trial) {
                model::Modules m{};
                m.swcomm3.mdc = mdc;
                m.swcomm3.msc = msc;
                m.swcomm3.mcgrd = mcgrd;
                m.swcomm3.kcgrd(1) = kcgrd;
                m.swcomm3.pnums(28) = 0.6F;
                m.swcomm3.pi2 = pi2;
                m.swcomm3.grav = grav;
                m.timecomm.dt = 600. + (static_cast<double>(unit(rng)) / 3.);
                differential::store(m);

                // A deep-water dispersion relation, roughened.
                std::vector<float> spcsig(nmsc);
                std::vector<float> cgo(nmsc * micmax);
                std::vector<float> kwave(nmsc * micmax);
                for (std::size_t i = 0; i < kwave.size(); ++i) {
                    cgo[i] = 1.F + (10.F * unit(rng));
                    kwave[i] = 0.01F + unit(rng);
                }
                for (std::size_t is = 0; is < nmsc; ++is) {
                    const float sig = 0.3F * std::pow(1.21F, static_cast<float>(is)) *
                                      (1.F + (0.01F * unit(rng)));
                    spcsig[is] = sig;
                    kwave[is] = (sig * sig / grav) * (1.F + (0.01F * unit(rng)));
                }
                // The fully developed sea's friction velocity is 0.35/sigma
                // or so, 0.5 to 1.2 here.
                std::vector<float> ustar(mcgrd);
                for (float& u : ustar) {
                    u = unit(rng);
                }
                if (trial == 1) {
                    ustar[kcgrd - 1] = 0.8F;
                } else if (trial == 2) {
                    ustar[kcgrd - 1] = 5.F;
                } else if (trial == 3) {
                    ustar[kcgrd - 1] = std::numeric_limits<float>::quiet_NaN();
                    kwave[1] = 0.F;
                }

                std::vector<float> ac2(nbins * mcgrd);
                std::vector<float> ac2old(nbins);
                const auto anybin = std::make_unique<bool[]>(nbins);
                std::vector<int> anybin_ref(nbins);
                for (float& a : ac2) {
                    a = unit(rng);
                }
                const float c_hj = static_cast<float>(
                    (static_cast<double>(((pi2 * pi2) * 3.0F) * 1.0E-7F) * m.timecomm.dt) *
                    static_cast<double>(spcsig[nmsc - 1]));
                const float spm_nond = (pi2 * 5.6F) * 1.0E-3F;
                for (std::size_t is = 0; is < nmsc; ++is) {
                    // Bins are placed by the fully developed sea's friction
                    // velocity when ustar is NaN, so that which MAX returns
                    // shows.
                    const float developed = (grav * spm_nond) / spcsig[is];
                    const float u = ustar[kcgrd - 1];
                    const float ufric_vel = std::isnan(u) ? developed : std::max(u, developed);
                    const float dac2mx =
                        std::abs((c_hj * ufric_vel) / (fortran::powi<3>(spcsig[is]) * kwave[is]));
                    const float scale = std::isfinite(dac2mx) ? dac2mx : 1.F;
                    for (std::size_t id = 0; id < mdc; ++id) {
                        const std::size_t bin = (is * std::size_t{mdc}) + id;
                        const float old = 3.F * scale * unit(rng);
                        float now = old + (scale * change(rng));
                        if (id == 2) {
                            now = old + dac2mx;
                        } else if (id == 3) {
                            now = old - dac2mx;
                        }
                        ac2old[bin] = old;
                        ac2[(std::size_t{kcgrd - 1} * nbins) + bin] = now;
                        anybin[bin] = unit(rng) < 0.8F;
                        anybin_ref[bin] = anybin[bin] ? 1 : 0;
                    }
                }
                if (trial == 3) {
                    ac2[(std::size_t{kcgrd - 1} * nbins) + 1] =
                        std::numeric_limits<float>::quiet_NaN();
                }
                std::vector<int> islmin(mcgrd);
                std::vector<int> nflim(mcgrd);
                for (std::size_t i = 0; i < mcgrd; ++i) {
                    islmin[i] = trial % 2 == 0 ? msc : 2;
                    nflim[i] = count(rng);
                }
                std::vector<float> ac2_ref = ac2;
                std::vector<int> islmin_ref = islmin;
                std::vector<int> nflim_ref = nflim;

                hjlim(m, ac2.data(), ac2old.data(), cgo.data(), kwave.data(), spcsig.data(),
                      anybin.get(), islmin.data(), nflim.data(), qb_loc, ustar.data());
                hjlim_(ac2_ref.data(), ac2old.data(), cgo.data(), kwave.data(), spcsig.data(),
                       anybin_ref.data(), islmin_ref.data(), nflim_ref.data(), &qb_loc,
                       ustar.data());

                const std::string name = "msc " + std::to_string(msc) + " qb_loc " +
                                         std::to_string(qb_loc) + " trial " + std::to_string(trial);
                EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "") << name;
                EXPECT_EQ(differential::mismatches<int>(islmin, islmin_ref), "") << name;
                EXPECT_EQ(differential::mismatches<int>(nflim, nflim_ref), "") << name;

                model::Modules after{};
                differential::load(after);
                EXPECT_TRUE(differential::differences(m, after).empty()) << name;
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
