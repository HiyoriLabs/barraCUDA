// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CALC_SDS and INTEGRATE against the reference. CALC_SDS gets the spectrum
// E(f) that SWCAP8 makes of JONSWAP-like seas, from low swell to steep wind
// seas, at depths from 0.5 to 1000 m on two frequency grids, some with empty
// frequencies, so that E is above its breaking threshold at some frequencies
// and below it at others. The cases run with the excess normalised by the
// threshold (UPWARDS) and by E, without and with the cumulative term (A2SDS 0
// and positive), and with P1SDS and P2SDS at their default 4 and at other
// values. INTEGRATE gets increasing frequencies and values over nine decades,
// some zero, for every number of points.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/calc_sds.hpp"
#include "physics/spectral_inputs.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

// Wrappers with explicit-shape arrays (sdsbabanin_wrappers.f90).
extern "C" void calc_sds_explicit_(const int* nfreq, const int* nk, const int* nkc,
                                   const float* edens, const float* f, float* kds,
                                   const float* anar_in, const int* testfl, const float* kwave,
                                   const float* cg);
extern "C" void integrate_explicit_(const int* n, float* ansnum, const float* x, const float* y,
                                    const int* np);

namespace barracuda::swan {
namespace {

struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
};
constexpr GridSpec kGrids[] = {{36, 40, 0.04F, 1.F}, {24, 30, 0.05F, 0.6F}};
constexpr float kDepths[] = {0.5F, 5.F, 50.F, 1000.F};

// E(f) (m2/Hz) and f (Hz) of an action density AC2(MDC,MSC), as SWCAP8
// computes them.
void frequency_spectrum(const model::Modules& m, const test::SpectralGrid& grid,
                        const std::vector<float>& ac2, std::vector<float>& edens,
                        std::vector<float>& f) {
    const auto& c3 = m.swcomm3;
    edens.assign(static_cast<std::size_t>(grid.msc), 0.F);
    f.assign(edens.size(), 0.F);
    for (int is = 1; is <= grid.msc; ++is) {
        const auto i = static_cast<std::size_t>(is - 1);
        for (int id = 1; id <= grid.mdc; ++id) {
            const auto j =
                static_cast<std::size_t>(id - 1) + static_cast<std::size_t>(grid.mdc) * i;
            edens[i] = edens[i] + grid.sigma(is) * ac2[j];
        }
        edens[i] = edens[i] * c3.ddir * (2.0F * c3.pi);
        f[i] = grid.sigma(is) / (2.0F * c3.pi);
    }
}

TEST(Integrate, MatchesReference) {
    std::mt19937 rng(2221);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    model::Modules m{};
    differential::store(m);
    for (int sample = 0; sample < 100; ++sample) {
        const int n = 1 + static_cast<int>(60.F * unit(rng));
        std::vector<float> x(static_cast<std::size_t>(n));
        std::vector<float> y(x.size());
        x[0] = 0.03F + 0.1F * unit(rng);
        for (std::size_t i = 1; i < x.size(); ++i) {
            x[i] = x[i - 1] * (1.02F + 0.2F * unit(rng));
        }
        for (float& value : y) {
            value = unit(rng) < 0.3F ? 0.F : math::pow(10.F, -6.F + 9.F * unit(rng));
        }
        const fortran::ArrayView<const float, 1> xv(x.data(), {n});
        const fortran::ArrayView<const float, 1> yv(y.data(), {n});
        for (int np = 0; np <= n; ++np) {
            float ansnum = -1.F;
            float ansnum_ref = -1.F;
            integrate(m, ansnum, xv, yv, np);
            integrate_explicit_(&n, &ansnum_ref, x.data(), y.data(), &np);
            EXPECT_EQ(
                differential::mismatches<float>(std::span(&ansnum, 1), std::span(&ansnum_ref, 1)),
                "")
                << "sample " << sample << ", NP " << np;
        }
    }
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(CalcSds, MatchesReference) {
    std::mt19937 rng(7);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int breaking = 0;
    int calm = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
        auto& c3 = m.swcomm3;
        const int msc = grid.msc;
        const int micmax = model::Swcomm3::micmax;
        for (const float depth : kDepths) {
            // CALC_SDS reads the first grid point only; the others differ.
            std::vector<float> depths(static_cast<std::size_t>(micmax));
            for (std::size_t ic = 0; ic < depths.size(); ++ic) {
                depths[ic] = depth * (1.F + 0.5F * static_cast<float>(ic));
            }
            const test::Dispersion waves = test::dispersion(m, io, grid, depths);
            for (int sample = 0; sample < 32; ++sample) {
                const float fp = 0.06F + 0.24F * unit(rng);
                const float hs = std::min(0.1F + 8.F * unit(rng) * unit(rng), 0.6F * depth);
                const std::vector<float> ac2 =
                    test::jonswap(m, grid, hs, fp, c3.pi2 * unit(rng), 2.F, rng);
                std::vector<float> edens;
                std::vector<float> f;
                frequency_spectrum(m, grid, ac2, edens, f);
                // Empty frequencies, as where SWAN's spectrum has no energy.
                if (sample % 3 == 2) {
                    for (float& e : edens) {
                        if (unit(rng) < 0.3F) {
                            e = 0.F;
                        }
                    }
                }
                // A NaN density in every eighth sample, which MAX(0.,DEDENS)
                // drops; and in others a NaN frequency, which makes T1 there
                // and T2 from there on NaN, and MAX(0.,T1) and MAX(0.,T2) drop.
                if (sample % 8 == 7) {
                    edens[static_cast<std::size_t>(msc / 2)] = differential::kNaN;
                } else if (sample % 8 == 3) {
                    f[static_cast<std::size_t>(msc / 2)] = differential::kNaN;
                }
                c3.upwards = (sample & 1) != 0;
                c3.a1sds = math::pow(10.F, -7.F + 1.7F * unit(rng));
                c3.a2sds = (sample & 2) != 0 ? math::pow(10.F, -6.F + 1.7F * unit(rng)) : 0.F;
                c3.p1sds = (sample & 4) != 0 ? 4.F : 2.F + 3.F * unit(rng);
                c3.p2sds = (sample & 8) != 0 ? 4.F : 2.F + 3.F * unit(rng);
                // ANAR_IN is not used; SWCAP8 passes 1.
                const std::vector<float> anar_in =
                    test::uniform(rng, static_cast<std::size_t>(msc), 0.5F, 1.5F);
                const bool testfl = false;
                std::vector<float> kds(static_cast<std::size_t>(msc),
                                       std::numeric_limits<float>::quiet_NaN());
                std::vector<float> kds_ref = kds;

                differential::store(m);
                calc_sds(m, msc, fortran::ArrayView<const float, 1>(edens.data(), {msc}),
                         fortran::ArrayView<const float, 1>(f.data(), {msc}),
                         fortran::ArrayView<float, 1>(kds.data(), {msc}),
                         fortran::ArrayView<const float, 1>(anar_in.data(), {msc}), testfl,
                         fortran::ArrayView<const float, 2>(waves.kwave.data(), {msc, micmax}),
                         fortran::ArrayView<const float, 2>(waves.cgo.data(), {msc, micmax}));
                const int testfl_ref = testfl ? 1 : 0;
                calc_sds_explicit_(&msc, &msc, &micmax, edens.data(), f.data(), kds_ref.data(),
                                   anar_in.data(), &testfl_ref, waves.kwave.data(),
                                   waves.cgo.data());

                const auto where = testing::Message()
                                   << "grid " << grid.mdc << "x" << msc << ", depth " << depth
                                   << ", sample " << sample;
                EXPECT_EQ(differential::mismatches<float>(kds, kds_ref), "") << where;
                for (const float value : kds_ref) {
                    if (value > 0.F) {
                        ++breaking;
                    } else {
                        ++calm;
                    }
                }

                model::Modules after{};
                differential::load(after);
                EXPECT_TRUE(differential::differences(m, after).empty()) << where;
            }
        }
    }
    // Frequencies that break and frequencies that do not, in a fair share.
    EXPECT_GT(breaking, 2000);
    EXPECT_GT(calm, 2000);
}

}  // namespace
}  // namespace barracuda::swan
