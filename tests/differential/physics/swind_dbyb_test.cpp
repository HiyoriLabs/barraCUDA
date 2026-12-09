// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND_DBYB against the reference: JONSWAP-like seas with noise under winds
// from calm to 40 m/s from random directions, at depths from 0.5 to 1000 m,
// on two frequency grids, with and without the linear input of SWIND0_NRL.
// Each case runs with scalar and vector stress, U10 and WNDSCL u* as the wind
// scale, with and without Zieger's negative input, and with input in all
// directions or with some left out, as ANYWND does. Some spectra have empty
// low-frequency bins, which SWIND_DBYB spreads evenly over the directions.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swind_dbyb.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

// gfortran's name for the module procedure.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __sdsbabanin_MOD_swind_dbyb(const float* spcsig, const float* thetaw,
                                            const float* kwave, const float* memsina,
                                            float* memsinb, const float* ac2, const float* ufric,
                                            const float* wind10, const float* spcdir,
                                            const int* anywnd, const float* cg, float* zelen);

namespace barracuda::swan {
namespace {

// The linear input of SWIND0_NRL at one grid point, (u* max(0, cos))**4 in
// the directions of the wind, scaled so that its stress is the given fraction
// of the stress of u*.
std::vector<float> linear_input(const model::Modules& m, const test::SpectralGrid& grid,
                                const test::Dispersion& waves, float ufric, float thetaw,
                                float fraction) {
    const auto& c3 = m.swcomm3;
    const auto mdc = static_cast<std::size_t>(grid.mdc);
    std::vector<double> a(mdc * static_cast<std::size_t>(grid.msc));
    double taux = 0.;
    double tauy = 0.;
    for (int is = 1; is <= grid.msc; ++is) {
        const auto sigma = static_cast<double>(grid.sigma(is));
        const auto cinv =
            static_cast<double>(waves.kwave[static_cast<std::size_t>(is - 1)]) / sigma;
        for (int id = 1; id <= grid.mdc; ++id) {
            const auto c = static_cast<double>(math::cos(grid.dir(id, 1) - thetaw));
            const double weight = c > 0. ? c * c * c * c : 0.;
            a[static_cast<std::size_t>(id - 1) + mdc * static_cast<std::size_t>(is - 1)] = weight;
            const double stress = weight * cinv * sigma * sigma * static_cast<double>(c3.frintf) *
                                  static_cast<double>(c3.ddir);
            taux += static_cast<double>(grid.dir(id, 2)) * stress;
            tauy += static_cast<double>(grid.dir(id, 3)) * stress;
        }
    }
    const double tau = std::sqrt(taux * taux + tauy * tauy) * static_cast<double>(c3.pwind(17)) *
                       static_cast<double>(c3.grav);
    const double target =
        static_cast<double>(fraction) * static_cast<double>(c3.pwind(16) * ufric * ufric);
    const double scale = tau > 0. ? target / tau : 0.;
    std::vector<float> memsina(a.size());
    std::transform(a.begin(), a.end(), memsina.begin(),
                   [scale](double v) { return static_cast<float>(v * scale); });
    return memsina;
}

struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
};

TEST(SwindDbyb, MatchesReference) {
    std::mt19937 rng(313);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int early = 0;
    int reduced = 0;
    for (const GridSpec spec : {GridSpec{36, 40, 0.04F, 1.F}, GridSpec{24, 30, 0.05F, 0.6F}}) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
        auto& c3 = m.swcomm3;
        c3.mcgrd = 4;
        c3.kcgrd(1) = 3;
        c3.icmax = 5;
        c3.pwind(9) = 1.28F / c3.rho;
        c3.pwind(16) = 1.28F;
        c3.pwind(17) = c3.rho;
        c3.wndscl = 32.F;
        const auto mdc = static_cast<std::size_t>(grid.mdc);
        const auto msc = static_cast<std::size_t>(grid.msc);
        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        const auto kcgrd1 = static_cast<std::size_t>(c3.kcgrd(1) - 1);
        const std::size_t here = mdc * msc * kcgrd1;

        for (const float depth : {0.5F, 5.F, 50.F, 1000.F}) {
            const std::vector<float> depths(model::Swcomm3::micmax, depth);
            const test::Dispersion waves = test::dispersion(m, io, grid, depths);
            for (const float u10 : {0.F, 2.F, 8.F, 15.F, 25.F, 40.F}) {
                for (int sample = 0; sample < 16; ++sample) {
                    c3.vector_tau = (sample & 1) != 0;
                    c3.true_u10 = (sample & 2) != 0;
                    c3.zieger = (sample & 4) != 0;
                    c3.rdcoef = c3.zieger ? 0.04F + 0.36F * unit(rng) : 0.F;
                    const bool masked = (sample & 8) != 0;

                    const float thetaw = c3.pi2 * unit(rng);
                    const float ufric = test::friction_velocity(u10);
                    test::Logicals anywnd(mdc);
                    for (std::size_t id = 0; id < mdc; ++id) {
                        anywnd.set(id, !masked || unit(rng) < 0.7F);
                    }

                    // A sea at the current grid point, and noise elsewhere.
                    std::vector<float> ac2 = test::uniform(rng, mdc * msc * mcgrd, 0.F, 1.E-3F);
                    const float fp = 0.06F + 0.34F * unit(rng);
                    const float hs = std::min(0.2F + 8.F * unit(rng), 0.5F * depth);
                    const std::vector<float> sea = test::jonswap(
                        m, grid, hs, fp, thetaw + 1.2F * (unit(rng) - 0.5F), 2.F, rng);
                    std::copy(sea.begin(), sea.end(),
                              ac2.begin() + static_cast<std::ptrdiff_t>(here));
                    if (unit(rng) < 0.5F) {
                        std::fill_n(ac2.begin() + static_cast<std::ptrdiff_t>(here), 2 * mdc, 0.F);
                    }

                    std::vector<float> memsina =
                        test::uniform(rng, mdc * msc * mcgrd, -1.E-3F, 1.E-3F);
                    if (unit(rng) < 0.8F) {
                        const std::vector<float> a =
                            linear_input(m, grid, waves, ufric, thetaw, 0.01F * unit(rng));
                        std::copy(a.begin(), a.end(),
                                  memsina.begin() + static_cast<std::ptrdiff_t>(here));
                    } else {
                        std::fill_n(memsina.begin() + static_cast<std::ptrdiff_t>(here), mdc * msc,
                                    0.F);
                    }
                    for (int i = 1; i <= 100; ++i) {
                        c3.rdfsin(i) = unit(rng);
                    }

                    std::vector<float> memsinb = test::uniform(rng, mdc * msc * mcgrd, -1.F, 1.F);
                    std::vector<float> zelen = test::uniform(rng, mcgrd, 0.F, 1.F);
                    std::vector<float> memsinb_ref = memsinb;
                    std::vector<float> zelen_ref = zelen;

                    differential::store(m);
                    swind_dbyb(m, io, grid.spcsig.data(), thetaw, waves.kwave.data(),
                               memsina.data(), memsinb.data(), ac2.data(), ufric, u10,
                               grid.spcdir.data(), anywnd.port(), waves.cgo.data(), zelen.data());
                    __sdsbabanin_MOD_swind_dbyb(grid.spcsig.data(), &thetaw, waves.kwave.data(),
                                                memsina.data(), memsinb_ref.data(), ac2.data(),
                                                &ufric, &u10, grid.spcdir.data(), anywnd.ref(),
                                                waves.cgo.data(), zelen_ref.data());
                    model::Modules after{};
                    differential::load(after);

                    // When CALC_LFACTOR returns early, it sets RDFSIN to 1 up
                    // to MSC and to 0 above, and leaves ZE unset, so both
                    // sides store zero in ZELEN: the reference because it is
                    // built with -finit-local-zero.
                    bool returned_early = after.swcomm3.rdfsin(grid.msc + 1) == 0.F;
                    for (int is = 1; is <= grid.msc; ++is) {
                        returned_early = returned_early && after.swcomm3.rdfsin(is) == 1.F;
                    }
                    if (returned_early) {
                        ++early;
                    } else {
                        ++reduced;
                    }

                    const auto where = testing::Message()
                                       << "grid " << grid.mdc << "x" << grid.msc << ", depth "
                                       << depth << ", U10 " << u10 << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(memsinb, memsinb_ref), "") << where;
                    EXPECT_EQ(differential::mismatches<float>(zelen, zelen_ref), "") << where;
                    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                }
            }
        }
    }
    // Both ways through CALC_LFACTOR, in a fair share of the cases.
    EXPECT_GT(early, 100);
    EXPECT_GT(reduced, 100);
}

}  // namespace
}  // namespace barracuda::swan
