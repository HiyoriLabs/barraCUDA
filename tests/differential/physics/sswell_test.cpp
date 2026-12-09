// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSWELL_ROGERS, SSWELL_ARDHUIN and SSWELL_ZIEGER against the reference:
// JONSWAP-like seas from calm to steep at depths from 0.5 to 1000 m on two
// frequency grids, orbital velocities that make the boundary layer laminar or
// turbulent, winds of 0 to 40 m/s from any direction, frequencies without
// energy, sweep ranges that cover the circle, wrap around or are empty, stop
// frequencies from none to all, and the test point output into PLSWEL.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <random>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/sswell_ardhuin.hpp"
#include "physics/sswell_rogers.hpp"
#include "physics/sswell_zieger.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
void sswell_rogers_explicit_(const int* msc, const int* micmax, const int* mdisp, const int* nptst,
                             const float* spcsig, const float* kwave, const int* idcmin,
                             const int* idcmax, const int* isstop, float* dissc1, const float* etot,
                             float* imatda, const float* urmstop, const float* grav,
                             const float* rhoaw, const int* mdc, const int* testfl,
                             const int* iptst, float* plswel, const float* cgo, const float* cdsv,
                             const float* feswell);
void sswell_ardhuin_explicit_(const int* msc, const int* micmax, const int* mdisp, const int* nptst,
                              const float* spcsig, const float* thetaw, const float* kwave,
                              const int* idcmin, const int* idcmax, const int* isstop,
                              float* dissc1, const float* etot, float* imatda, const float* spcdir,
                              const float* ufric, const float* urmstop, const float* grav,
                              const float* rhoaw, const int* testfl, const int* iptst,
                              float* plswel, const int* mdc, const float* cgo, const float* cdsv);
void sswell_zieger_explicit_(const int* msc, const int* micmax, const int* mdisp, const int* nptst,
                             const int* mcgrd, const float* spcsig, const float* kwave,
                             const float* ac2, const float* cg, const int* isstop,
                             const int* idcmin, const int* idcmax, const int* mdc, float* dissc1,
                             float* imatda, const int* testfl, const int* iptst, float* plswel);
}

namespace barracuda::swan {
namespace {

using Reals1 = fortran::ArrayView<const float, 1>;
using Reals2 = fortran::ArrayView<const float, 2>;
using Ints1 = fortran::ArrayView<const int, 1>;

struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
};
constexpr GridSpec kGrids[] = {{36, 40, 0.04F, 1.F}, {24, 30, 0.05F, 0.6F}};
constexpr float kDepths[] = {0.5F, 5.F, 50.F, 1000.F};
constexpr int kSamples = 64;
constexpr int kNptst = 3;
constexpr int kMicmax = model::Swcomm3::micmax;
constexpr int kMdisp = model::Swcomm3::mdisp;

// One depth per grid point of the stencil, increasing from depth.
std::vector<float> stencil_depths(float depth) {
    std::vector<float> depths(static_cast<std::size_t>(kMicmax));
    for (std::size_t ic = 0; ic < depths.size(); ++ic) {
        depths[ic] = depth * (1.F + 0.5F * static_cast<float>(ic));
    }
    return depths;
}

// The total energy ETOT and the rms orbital velocity amplitude URMSTOP of a
// sea of significant wave height hs and peak frequency fp, the velocity
// varied by a factor of up to 2 either way, or a calm.
struct SeaState {
    float etot;
    float urmstop;
};

SeaState sea_state(std::mt19937& rng, float depth, float pi2) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float hs = std::min(0.01F + 10.F * unit(rng) * unit(rng), 0.6F * depth);
    const float fp = 0.05F + 0.25F * unit(rng);
    const float spread = math::pow(2.F, 2.F * unit(rng) - 1.F);
    if (unit(rng) < 0.05F) {
        return {0.F, 0.F};
    }
    return {hs * hs / 16.F, hs * pi2 * fp / 4.F * spread};
}

// Whether SSWELL_ROGERS and SSWELL_ARDHUIN see a turbulent (1) or laminar
// (-1) boundary layer, or one too close to the critical Reynolds number of
// 2E5 to tell (0).
int regime(const SeaState& sea) {
    const double reynolds = 4. * std::sqrt(2.) * static_cast<double>(sea.urmstop) * 2. *
                            std::sqrt(static_cast<double>(sea.etot)) / 1.51E-5;
    if (reynolds > 2.2E5) {
        return 1;
    }
    return reynolds < 1.8E5 ? -1 : 0;
}

// IMATDA(MDC,MSC), DISSC1(MDC,MSC,MDISP) and PLSWEL(MDC,MSC,NPTST).
struct Sinks {
    std::vector<float> imatda;
    std::vector<float> dissc1;
    std::vector<float> plswel;
};

Sinks sinks(std::mt19937& rng, const test::SpectralGrid& grid) {
    const auto n = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc);
    return {test::uniform(rng, n, 0.F, 1.E-3F),
            test::uniform(rng, n * static_cast<std::size_t>(kMdisp), 0.F, 1.E-3F),
            test::uniform(rng, n * static_cast<std::size_t>(kNptst), -1.E-3F, 1.E-3F)};
}

void expect_same(const Sinks& port, const Sinks& ref, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "") << where;
    EXPECT_EQ(differential::mismatches<float>(port.dissc1, ref.dissc1), "") << where;
    EXPECT_EQ(differential::mismatches<float>(port.plswel, ref.plswel), "") << where;
}

void expect_modules_unchanged(const model::Modules& m, const testing::Message& where) {
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
}

TEST(SswellRogers, MatchesReference) {
    std::mt19937 rng(1725);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int laminar = 0;
    int turbulent = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
        const float grav = m.swcomm3.grav;
        const int mdc = grid.mdc;
        const int msc = grid.msc;
        const int micmax = kMicmax;
        const int mdisp = kMdisp;
        const int nptst = kNptst;
        std::uniform_int_distribution<int> test_point(1, kNptst);
        std::uniform_int_distribution<int> stop(0, grid.msc);
        for (const float depth : kDepths) {
            const test::Dispersion waves = test::dispersion(m, io, grid, stencil_depths(depth));
            for (int sample = 0; sample < kSamples; ++sample) {
                const SeaState sea = sea_state(rng, depth, m.swcomm3.pi2);
                const float rhoaw = (1.2F + 0.1F * unit(rng)) / 1025.F;
                const float cdsv = 0.5F + 1.5F * unit(rng);
                const float feswell = 0.001F + 0.006F * unit(rng);
                const test::Sweep sweep = test::sweep(mdc, msc, rng);
                const int isstop = stop(rng);
                const bool testfl = (sample & 1) != 0;
                const int testfl_ref = testfl ? 1 : 0;
                const int iptst = test_point(rng);
                Sinks port = sinks(rng, grid);
                Sinks ref = port;

                differential::store(m);
                sswell_rogers(
                    m, Reals1(grid.spcsig.data(), {msc}), Reals2(waves.kwave.data(), {msc, micmax}),
                    Ints1(sweep.idcmin.data(), {msc}), Ints1(sweep.idcmax.data(), {msc}), isstop,
                    fortran::ArrayView<float, 3>(port.dissc1.data(), {mdc, msc, mdisp}), sea.etot,
                    fortran::ArrayView<float, 2>(port.imatda.data(), {mdc, msc}), sea.urmstop, grav,
                    rhoaw, mdc, testfl, iptst,
                    fortran::ArrayView<float, 3>(port.plswel.data(), {mdc, msc, nptst}),
                    Reals2(waves.cgo.data(), {msc, micmax}), cdsv, feswell);
                sswell_rogers_explicit_(
                    &msc, &micmax, &mdisp, &nptst, grid.spcsig.data(), waves.kwave.data(),
                    sweep.idcmin.data(), sweep.idcmax.data(), &isstop, ref.dissc1.data(), &sea.etot,
                    ref.imatda.data(), &sea.urmstop, &grav, &rhoaw, &mdc, &testfl_ref, &iptst,
                    ref.plswel.data(), waves.cgo.data(), &cdsv, &feswell);

                const auto where = testing::Message() << "grid " << mdc << "x" << msc << ", depth "
                                                      << depth << ", sample " << sample;
                expect_same(port, ref, where);
                expect_modules_unchanged(m, where);
                const int kind = regime(sea);
                laminar += kind < 0 ? 1 : 0;
                turbulent += kind > 0 ? 1 : 0;
            }
        }
    }
    EXPECT_GT(laminar, 100);
    EXPECT_GT(turbulent, 50);
}

TEST(SswellArdhuin, MatchesReference) {
    std::mt19937 rng(1907);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int laminar = 0;
    int turbulent = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
        const float grav = m.swcomm3.grav;
        const float pi = m.swcomm3.pi;
        const int mdc = grid.mdc;
        const int msc = grid.msc;
        const int micmax = kMicmax;
        const int mdisp = kMdisp;
        const int nptst = kNptst;
        std::uniform_int_distribution<int> test_point(1, kNptst);
        std::uniform_int_distribution<int> stop(0, grid.msc);
        for (const float depth : kDepths) {
            const test::Dispersion waves = test::dispersion(m, io, grid, stencil_depths(depth));
            for (int sample = 0; sample < kSamples; ++sample) {
                const SeaState sea = sea_state(rng, depth, m.swcomm3.pi2);
                // WINDP1's direction from ATAN2, and the friction velocity of
                // a wind of 0 to 40 m/s.
                const float thetaw = pi * (2.F * unit(rng) - 1.F);
                const float ufric = test::friction_velocity(40.F * unit(rng));
                const float rhoaw = (1.2F + 0.1F * unit(rng)) / 1025.F;
                const float cdsv = 0.5F + 1.5F * unit(rng);
                const test::Sweep sweep = test::sweep(mdc, msc, rng);
                const int isstop = stop(rng);
                const bool testfl = (sample & 1) != 0;
                const int testfl_ref = testfl ? 1 : 0;
                const int iptst = test_point(rng);
                Sinks port = sinks(rng, grid);
                Sinks ref = port;

                differential::store(m);
                sswell_ardhuin(
                    m, Reals1(grid.spcsig.data(), {msc}), thetaw,
                    Reals2(waves.kwave.data(), {msc, micmax}), Ints1(sweep.idcmin.data(), {msc}),
                    Ints1(sweep.idcmax.data(), {msc}), isstop,
                    fortran::ArrayView<float, 3>(port.dissc1.data(), {mdc, msc, mdisp}), sea.etot,
                    fortran::ArrayView<float, 2>(port.imatda.data(), {mdc, msc}),
                    Reals2(grid.spcdir.data(), {mdc, 6}), ufric, sea.urmstop, grav, rhoaw, testfl,
                    iptst, fortran::ArrayView<float, 3>(port.plswel.data(), {mdc, msc, nptst}), mdc,
                    Reals2(waves.cgo.data(), {msc, micmax}), cdsv);
                sswell_ardhuin_explicit_(
                    &msc, &micmax, &mdisp, &nptst, grid.spcsig.data(), &thetaw, waves.kwave.data(),
                    sweep.idcmin.data(), sweep.idcmax.data(), &isstop, ref.dissc1.data(), &sea.etot,
                    ref.imatda.data(), grid.spcdir.data(), &ufric, &sea.urmstop, &grav, &rhoaw,
                    &testfl_ref, &iptst, ref.plswel.data(), &mdc, waves.cgo.data(), &cdsv);

                const auto where = testing::Message() << "grid " << mdc << "x" << msc << ", depth "
                                                      << depth << ", sample " << sample;
                expect_same(port, ref, where);
                expect_modules_unchanged(m, where);
                const int kind = regime(sea);
                laminar += kind < 0 ? 1 : 0;
                turbulent += kind > 0 ? 1 : 0;
            }
        }
    }
    EXPECT_GT(laminar, 100);
    EXPECT_GT(turbulent, 50);
}

TEST(SswellZieger, MatchesReference) {
    std::mt19937 rng(2065);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    // Frequencies up to isstop whose spectrum is empty, the case where SWAN
    // replaces the directional distribution by 1.
    int empty = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
        auto& c3 = m.swcomm3;
        c3.mcgrd = 4;
        const int mdc = grid.mdc;
        const int msc = grid.msc;
        const int micmax = kMicmax;
        const int mdisp = kMdisp;
        const int nptst = kNptst;
        const int mcgrd = c3.mcgrd;
        const auto plane = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
        std::uniform_int_distribution<int> point(1, c3.mcgrd);
        std::uniform_int_distribution<int> test_point(1, kNptst);
        std::uniform_int_distribution<int> stop(0, grid.msc);
        const int empties[] = {0, 0, 0, 1, 2, 3, msc};
        std::uniform_int_distribution<std::size_t> pick_empties(0, std::size(empties) - 1);
        for (const float depth : kDepths) {
            const test::Dispersion waves = test::dispersion(m, io, grid, stencil_depths(depth));
            for (int sample = 0; sample < kSamples; ++sample) {
                c3.kcgrd(1) = point(rng);
                // WW3's B1 of 0.00025, Young et al. (2013)'s 0.0014, or between.
                c3.b1z = (sample & 2) != 0   ? 0.00025F
                         : (sample & 4) != 0 ? 0.0014F
                                             : 0.0001F + 0.002F * unit(rng);
                std::vector<float> ac2;
                for (int ic = 1; ic <= mcgrd; ++ic) {
                    const float hs = std::min(0.01F + 10.F * unit(rng) * unit(rng), 0.6F * depth);
                    const std::vector<float> spectrum =
                        test::jonswap(m, grid, hs, 0.05F + 0.25F * unit(rng), c3.pi2 * unit(rng),
                                      1.F + 7.F * unit(rng), rng);
                    ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
                }
                // The lowest frequencies at the current point have no energy.
                const int nempty = empties[pick_empties(rng)];
                const auto first = static_cast<std::size_t>(c3.kcgrd(1) - 1) * plane;
                std::fill_n(ac2.begin() + static_cast<std::ptrdiff_t>(first),
                            static_cast<std::size_t>(nempty) * static_cast<std::size_t>(mdc), 0.F);
                const test::Sweep sweep = test::sweep(mdc, msc, rng);
                const int isstop = stop(rng);
                const bool testfl = (sample & 1) != 0;
                const int testfl_ref = testfl ? 1 : 0;
                const int iptst = test_point(rng);
                Sinks port = sinks(rng, grid);
                Sinks ref = port;

                differential::store(m);
                sswell_zieger(
                    m, Reals1(grid.spcsig.data(), {msc}), Reals2(waves.kwave.data(), {msc, micmax}),
                    fortran::ArrayView<const float, 3>(ac2.data(), {mdc, msc, mcgrd}),
                    Reals2(waves.cgo.data(), {msc, micmax}), isstop,
                    Ints1(sweep.idcmin.data(), {msc}), Ints1(sweep.idcmax.data(), {msc}), mdc,
                    fortran::ArrayView<float, 3>(port.dissc1.data(), {mdc, msc, mdisp}),
                    fortran::ArrayView<float, 2>(port.imatda.data(), {mdc, msc}), testfl, iptst,
                    fortran::ArrayView<float, 3>(port.plswel.data(), {mdc, msc, nptst}));
                sswell_zieger_explicit_(&msc, &micmax, &mdisp, &nptst, &mcgrd, grid.spcsig.data(),
                                        waves.kwave.data(), ac2.data(), waves.cgo.data(), &isstop,
                                        sweep.idcmin.data(), sweep.idcmax.data(), &mdc,
                                        ref.dissc1.data(), ref.imatda.data(), &testfl_ref, &iptst,
                                        ref.plswel.data());

                const auto where = testing::Message()
                                   << "grid " << mdc << "x" << msc << ", depth " << depth
                                   << ", sample " << sample << ", empty " << nempty;
                expect_same(port, ref, where);
                expect_modules_unchanged(m, where);
                empty += std::min(nempty, isstop);
            }
        }
    }
    EXPECT_GT(empty, 100);
}

}  // namespace
}  // namespace barracuda::swan
