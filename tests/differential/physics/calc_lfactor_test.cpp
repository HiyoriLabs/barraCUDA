// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CALC_LFACTOR and CALC_TAU_TOTAL against the reference. The input is the
// wind input of SWIND_DBYB for JONSWAP-like seas under winds from calm to
// 40 m/s from random directions, at depths from 0.5 to 1000 m, on two
// frequency grids; its growth rate is scaled so that its stress ranges from
// far below to far above the stress of the friction velocity, so that
// CALC_LFACTOR both returns early and iterates to a reduction. Each case
// runs with scalar and vector stress, U10 and WNDSCL u* as the wind scale,
// and with input in all directions or with some left out, as ANYWND does.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "mathlib/math.hpp"
#include "physics/calc_lfactor.hpp"
#include "physics/spectral_inputs.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

// Wrappers with explicit-shape arrays (sdsbabanin_wrappers.f90).
extern "C" void calc_lfactor_explicit_(
    const int* ndir, const int* nf, const int* nlfactor, const int* npwind,
    const float* taux_linear, const float* tauy_linear, float* lfactor_l, const float* s_in,
    const float* ufric, const float* pwind, const float* ddir_rad, const float* sigma_s,
    const float* frintf, const float* cinv_s, const float* grav, const float* wind10,
    const int* testfl, const float* spcdir, const int* vector_tau, const int* true_u10,
    const float* ctheta_wind, const float* stheta_wind, float* ze);
extern "C" void calc_tau_total_explicit_(
    const int* ndir, const int* nf, const int* nlfactor, float* tau_total, float* lfactor,
    const float* reduc, const float* s_in, const float* df, const float* cinv, const float* wind10,
    const float* grav, const float* rhow, const float* spcdir, const float* ddir_rad,
    const int* vector_tau, const int* true_u10, const float* ufric, const float* tau_visc_x,
    const float* tau_visc_y, float* tau_sin_x, float* tau_sin_y, const float* taux_l,
    const float* tauy_l, const float* sigma, const int* testfl);

namespace barracuda::swan {
namespace {

// RDFSIN(100) receives LFACTOR_L in SWIND_DBYB.
constexpr int kLfactorSize = 100;

// One sea state and wind, with the wind input of SWIND_DBYB for it.
struct Case {
    float wind10 = 0.F;
    float ufric = 0.F;
    float thetaw = 0.F;
    bool vector_tau = false;
    bool true_u10 = false;
    std::vector<float> cinv;  // CINV(MSC), 1/c
    std::vector<float> s_in;  // S_IN(MDC,MSC)
    float taux_l = 0.F;
    float tauy_l = 0.F;
};

// SWIND_DBYB's input (gamma sigma rho_a/rho_w) E in the directions of
// ANYWND, with the growth rate gamma = gscale max(0, U/c cos - 1)**2 and
// gscale for SWIND_DBYB's G sqrt(Bn). The stress of the linear input is a
// small fraction of the stress of the friction velocity, as SWIND0_NRL
// limits it.
Case make_case(const model::Modules& m, const test::SpectralGrid& grid,
               const test::Dispersion& waves, float depth, float u10, int sample,
               std::mt19937& rng) {
    const auto& c3 = m.swcomm3;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    Case c;
    c.wind10 = u10;
    c.ufric = test::friction_velocity(u10);
    c.thetaw = c3.pi2 * unit(rng);
    c.vector_tau = (sample & 1) != 0;
    c.true_u10 = (sample & 2) != 0;
    const bool masked = (sample & 4) != 0;

    const float fp = 0.06F + 0.24F * unit(rng);
    const float hs = std::min(0.2F + 6.F * unit(rng), 0.5F * depth);
    const std::vector<float> ac2 =
        test::jonswap(m, grid, hs, fp, c.thetaw + 0.8F * (unit(rng) - 0.5F), 2.F, rng);
    const float gscale = math::pow(10.F, -2.5F + 2.F * unit(rng));
    std::vector<bool> anywnd(static_cast<std::size_t>(grid.mdc));
    for (std::size_t id = 0; id < anywnd.size(); ++id) {
        anywnd[id] = !masked || unit(rng) < 0.7F;
    }
    const float temp2 = c.true_u10 ? c.wind10 : c3.wndscl * c.ufric;
    const float ctw = math::cos(c.thetaw);
    const float stw = math::sin(c.thetaw);

    const auto mdc = static_cast<std::size_t>(grid.mdc);
    c.cinv.resize(static_cast<std::size_t>(grid.msc));
    c.s_in.resize(mdc * c.cinv.size());
    for (int is = 1; is <= grid.msc; ++is) {
        const float sigma = grid.sigma(is);
        const float cinv = waves.kwave[static_cast<std::size_t>(is - 1)] / sigma;
        c.cinv[static_cast<std::size_t>(is - 1)] = cinv;
        for (int id = 1; id <= grid.mdc; ++id) {
            const float cosdif = grid.dir(id, 2) * ctw + grid.dir(id, 3) * stw;
            const float excess = std::max(0.F, temp2 * cinv * cosdif - 1.F);
            const float gamma = gscale * excess * excess;
            const auto i =
                static_cast<std::size_t>(id - 1) + mdc * static_cast<std::size_t>(is - 1);
            const bool wind = anywnd[static_cast<std::size_t>(id - 1)];
            c.s_in[i] = wind ? gamma * sigma * c3.pwind(9) * ac2[i] * sigma : 0.F;
        }
    }
    const float tau_max = c.ufric * c.ufric * c3.pwind(16);
    c.taux_l = 0.01F * tau_max * (unit(rng) - 0.5F);
    c.tauy_l = 0.01F * tau_max * (unit(rng) - 0.5F);
    return c;
}

// SWAN's spectral grid and constants for a test, with SWIND_DBYB's settings.
struct State {
    model::Modules m{};
    fortran::Io io;
    test::SpectralGrid grid;

    State(int mdc, int msc, float flow, float fhigh) {
        grid = test::spectral_grid(m, mdc, msc, flow, fhigh);
        auto& c3 = m.swcomm3;
        c3.pwind(9) = 1.28F / c3.rho;
        c3.pwind(16) = 1.28F;
        c3.pwind(17) = c3.rho;
        c3.wndscl = 32.F;
    }
};

struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
};
constexpr GridSpec kGrids[] = {{36, 40, 0.04F, 1.F}, {24, 30, 0.05F, 0.6F}};
constexpr float kDepths[] = {0.5F, 5.F, 50.F, 1000.F};
constexpr float kWinds[] = {0.F, 2.F, 8.F, 15.F, 25.F, 40.F};

int to_int(bool value) {
    return value ? 1 : 0;
}

// The bits of values, as a line of text.
std::string bits(std::span<const float> values) {
    std::ostringstream text;
    text << std::hex;
    for (const float value : values) {
        text << std::bit_cast<std::uint32_t>(value) << ' ';
    }
    text << '\n';
    return text.str();
}

TEST(CalcTauTotal, MatchesReference) {
    std::mt19937 rng(1203);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    for (const GridSpec& spec : kGrids) {
        State state(spec.mdc, spec.msc, spec.flow, spec.fhigh);
        model::Modules& m = state.m;
        const test::SpectralGrid& grid = state.grid;
        const auto& c3 = m.swcomm3;
        const int ndir = grid.mdc;
        const int nf = grid.msc;
        std::vector<float> df(static_cast<std::size_t>(nf));
        for (int is = 1; is <= nf; ++is) {
            df[static_cast<std::size_t>(is - 1)] = grid.sigma(is) * c3.frintf / c3.pi2;
        }
        for (const float depth : kDepths) {
            const std::vector<float> depths(model::Swcomm3::micmax, depth);
            const test::Dispersion waves = test::dispersion(m, state.io, grid, depths);
            for (const float u10 : kWinds) {
                for (int sample = 0; sample < 8; ++sample) {
                    const Case c = make_case(m, grid, waves, depth, u10, sample, rng);
                    const float tau_visc = 1.E-3F * c.ufric * c.ufric * unit(rng);
                    const float tau_visc_x = tau_visc * math::cos(c.thetaw);
                    const float tau_visc_y = tau_visc * math::sin(c.thetaw);
                    for (const float reduc : {0.F, 0.05F + unit(rng), 1.E3F * unit(rng)}) {
                        std::vector<float> lfactor = test::uniform(rng, kLfactorSize, 0.F, 1.F);
                        std::vector<float> lfactor_ref = lfactor;
                        float tau_total = 0.F;
                        float tau_sin_x = 0.F;
                        float tau_sin_y = 0.F;
                        float tau_total_ref = 0.F;
                        float tau_sin_x_ref = 0.F;
                        float tau_sin_y_ref = 0.F;
                        const bool testfl = false;

                        differential::store(m);
                        calc_tau_total(
                            m, state.io, tau_total,
                            fortran::ArrayView<float, 1>(lfactor.data(), {kLfactorSize}), reduc,
                            fortran::ArrayView<const float, 2>(c.s_in.data(), {ndir, nf}),
                            fortran::ArrayView<const float, 1>(df.data(), {nf}),
                            fortran::ArrayView<const float, 1>(c.cinv.data(), {nf}), c.wind10,
                            c3.grav, c3.pwind(17),
                            fortran::ArrayView<const float, 2>(grid.spcdir.data(), {ndir, 6}),
                            c3.ddir, c.vector_tau, c.true_u10, c.ufric, tau_visc_x, tau_visc_y,
                            tau_sin_x, tau_sin_y, c.taux_l, c.tauy_l,
                            fortran::ArrayView<const float, 1>(grid.spcsig.data(), {nf}), testfl);
                        const int nlfactor = kLfactorSize;
                        const int vector_tau = to_int(c.vector_tau);
                        const int true_u10 = to_int(c.true_u10);
                        const int testfl_ref = to_int(testfl);
                        calc_tau_total_explicit_(
                            &ndir, &nf, &nlfactor, &tau_total_ref, lfactor_ref.data(), &reduc,
                            c.s_in.data(), df.data(), c.cinv.data(), &c.wind10, &c3.grav,
                            &c3.pwind(17), grid.spcdir.data(), &c3.ddir, &vector_tau, &true_u10,
                            &c.ufric, &tau_visc_x, &tau_visc_y, &tau_sin_x_ref, &tau_sin_y_ref,
                            &c.taux_l, &c.tauy_l, grid.spcsig.data(), &testfl_ref);

                        const auto where = testing::Message()
                                           << "grid " << grid.mdc << "x" << grid.msc << ", depth "
                                           << depth << ", U10 " << u10 << ", sample " << sample
                                           << ", REDUC " << reduc;
                        EXPECT_EQ(differential::mismatches<float>(lfactor, lfactor_ref), "")
                            << where;
                        const float port[] = {tau_total, tau_sin_x, tau_sin_y};
                        const float ref[] = {tau_total_ref, tau_sin_x_ref, tau_sin_y_ref};
                        EXPECT_EQ(differential::mismatches<float>(port, ref), "") << where;

                        model::Modules after{};
                        differential::load(after);
                        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                    }
                }
            }
        }
    }
}

// A NaN REDUC makes AEXP NaN, which MIN(1.0,AEXP(IS)) drops. The other order
// makes the stress NaN, on which CALC_TAU_TOTAL stops the run, so each side
// runs in a child of its own, and prints LFACTOR and the stresses when it
// returns.
TEST(CalcTauTotal, NaNReduc) {
    std::mt19937 rng(1204);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    State state(36, 40, 0.04F, 1.F);
    model::Modules& m = state.m;
    const test::SpectralGrid& grid = state.grid;
    const auto& c3 = m.swcomm3;
    const int ndir = grid.mdc;
    const int nf = grid.msc;
    std::vector<float> df(static_cast<std::size_t>(nf));
    for (int is = 1; is <= nf; ++is) {
        df[static_cast<std::size_t>(is - 1)] = grid.sigma(is) * c3.frintf / c3.pi2;
    }
    const float depth = 50.F;
    const std::vector<float> depths(model::Swcomm3::micmax, depth);
    const test::Dispersion waves = test::dispersion(m, state.io, grid, depths);
    const float reduc = differential::kNaN;
    for (const float u10 : {8.F, 25.F}) {
        // Scalar and vector stress, with U10 or u* the wind scale.
        for (int sample = 0; sample < 4; ++sample) {
            const Case c = make_case(m, grid, waves, depth, u10, sample, rng);
            const float tau_visc = 1.E-3F * c.ufric * c.ufric * unit(rng);
            const float tau_visc_x = tau_visc * math::cos(c.thetaw);
            const float tau_visc_y = tau_visc * math::sin(c.thetaw);
            std::vector<float> lfactor = test::uniform(rng, kLfactorSize, 0.F, 1.F);
            const bool testfl = false;

            differential::store(m);
            const differential::io::Exit reference = differential::io::run_child([&] {
                const int nlfactor = kLfactorSize;
                const int vector_tau = to_int(c.vector_tau);
                const int true_u10 = to_int(c.true_u10);
                const int testfl_ref = to_int(testfl);
                std::array<float, 3> stress{};
                calc_tau_total_explicit_(&ndir, &nf, &nlfactor, &stress[0], lfactor.data(), &reduc,
                                         c.s_in.data(), df.data(), c.cinv.data(), &c.wind10,
                                         &c3.grav, &c3.pwind(17), grid.spcdir.data(), &c3.ddir,
                                         &vector_tau, &true_u10, &c.ufric, &tau_visc_x, &tau_visc_y,
                                         &stress[1], &stress[2], &c.taux_l, &c.tauy_l,
                                         grid.spcsig.data(), &testfl_ref);
                (void)differential::io::reference_flush(6);
                (void)std::fputs((bits(lfactor) + bits(stress)).c_str(), stdout);
            });
            const differential::io::Exit port = differential::io::run_child([&] {
                fortran::Io io;
                std::array<float, 3> stress{};
                calc_tau_total(
                    m, io, stress[0], fortran::ArrayView<float, 1>(lfactor.data(), {kLfactorSize}),
                    reduc, fortran::ArrayView<const float, 2>(c.s_in.data(), {ndir, nf}),
                    fortran::ArrayView<const float, 1>(df.data(), {nf}),
                    fortran::ArrayView<const float, 1>(c.cinv.data(), {nf}), c.wind10, c3.grav,
                    c3.pwind(17), fortran::ArrayView<const float, 2>(grid.spcdir.data(), {ndir, 6}),
                    c3.ddir, c.vector_tau, c.true_u10, c.ufric, tau_visc_x, tau_visc_y, stress[1],
                    stress[2], c.taux_l, c.tauy_l,
                    fortran::ArrayView<const float, 1>(grid.spcsig.data(), {nf}), testfl);
                (void)io.flush(6);
                (void)std::fputs((bits(lfactor) + bits(stress)).c_str(), stdout);
            });

            const auto where = testing::Message() << "U10 " << u10 << ", sample " << sample;
            EXPECT_EQ(port.status, reference.status) << where;
            EXPECT_EQ(port.out, reference.out) << where;
            // The reference returns, and prints its two lines only.
            EXPECT_EQ(std::count(reference.out.begin(), reference.out.end(), '\n'), 2) << where;
        }
    }
}

TEST(CalcLfactor, MatchesReference) {
    std::mt19937 rng(769);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int early = 0;
    int reduced = 0;
    for (const GridSpec& spec : kGrids) {
        State state(spec.mdc, spec.msc, spec.flow, spec.fhigh);
        model::Modules& m = state.m;
        const test::SpectralGrid& grid = state.grid;
        const auto& c3 = m.swcomm3;
        const int ndir = grid.mdc;
        const int nf = grid.msc;
        for (const float depth : kDepths) {
            const std::vector<float> depths(model::Swcomm3::micmax, depth);
            const test::Dispersion waves = test::dispersion(m, state.io, grid, depths);
            for (const float u10 : kWinds) {
                for (int sample = 0; sample < 8; ++sample) {
                    const Case c = make_case(m, grid, waves, depth, u10, sample, rng);
                    const float ctw = math::cos(c.thetaw);
                    const float stw = math::sin(c.thetaw);
                    const bool testfl = false;
                    std::vector<float> lfactor = test::uniform(rng, kLfactorSize, 0.F, 1.F);
                    std::vector<float> lfactor_ref = lfactor;
                    // ZE keeps its value when CALC_LFACTOR returns early.
                    const float ze_in = unit(rng);
                    float ze = ze_in;
                    float ze_ref = ze_in;

                    differential::store(m);
                    calc_lfactor(
                        m, state.io, c.taux_l, c.tauy_l,
                        fortran::ArrayView<float, 1>(lfactor.data(), {kLfactorSize}),
                        fortran::ArrayView<const float, 2>(c.s_in.data(), {ndir, nf}), c.ufric,
                        fortran::ArrayView<const float, 1>(c3.pwind.data(),
                                                           {model::Swcomm3::mwind}),
                        c3.ddir, fortran::ArrayView<const float, 1>(grid.spcsig.data(), {nf}),
                        c3.frintf, fortran::ArrayView<const float, 1>(c.cinv.data(), {nf}), c3.grav,
                        c.wind10, testfl,
                        fortran::ArrayView<const float, 2>(grid.spcdir.data(), {ndir, 6}),
                        c.vector_tau, c.true_u10, ctw, stw, ze);
                    const int nlfactor = kLfactorSize;
                    const int npwind = model::Swcomm3::mwind;
                    const int vector_tau = to_int(c.vector_tau);
                    const int true_u10 = to_int(c.true_u10);
                    const int testfl_ref = to_int(testfl);
                    calc_lfactor_explicit_(
                        &ndir, &nf, &nlfactor, &npwind, &c.taux_l, &c.tauy_l, lfactor_ref.data(),
                        c.s_in.data(), &c.ufric, c3.pwind.data(), &c3.ddir, grid.spcsig.data(),
                        &c3.frintf, c.cinv.data(), &c3.grav, &c.wind10, &testfl_ref,
                        grid.spcdir.data(), &vector_tau, &true_u10, &ctw, &stw, &ze_ref);

                    const auto where = testing::Message()
                                       << "grid " << grid.mdc << "x" << grid.msc << ", depth "
                                       << depth << ", U10 " << u10 << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(lfactor, lfactor_ref), "") << where;
                    EXPECT_EQ(
                        differential::mismatches<float>(std::span(&ze, 1), std::span(&ze_ref, 1)),
                        "")
                        << where;
                    if (ze_ref == ze_in) {
                        ++early;
                    } else {
                        ++reduced;
                    }

                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                }
            }
        }
    }
    // Both ways through CALC_LFACTOR, in a fair share of the cases.
    EXPECT_GT(early, 50);
    EXPECT_GT(reduced, 50);
}

// CALC_LFACTOR stops the run when its stress is NaN, so the cases with a NaN
// input run each side in a child of its own and compare how it ends: what it
// writes to the screen, its exit status, and LFACTOR and ZE if it returns.
// A NaN U10 above 14.67 m/s, where the input does not scale with it, is
// dropped by MIN(WIND10,14.66666666); a NaN u* makes the stress cap NaN,
// which MIN((0.9*TAU_TOTAL_MAX),TAU_VISC) passes on.
TEST(CalcLfactor, NaNInputs) {
    std::mt19937 rng(770);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    State state(36, 40, 0.04F, 1.F);
    model::Modules& m = state.m;
    const test::SpectralGrid& grid = state.grid;
    const auto& c3 = m.swcomm3;
    const int ndir = grid.mdc;
    const int nf = grid.msc;
    const float depth = 50.F;
    const std::vector<float> depths(model::Swcomm3::micmax, depth);
    const test::Dispersion waves = test::dispersion(m, state.io, grid, depths);
    int stopped = 0;
    for (const bool nan_ufric : {false, true}) {
        // The input in some directions only, with scalar and vector stress.
        for (const int sample : {4, 5}) {
            Case c = make_case(m, grid, waves, depth, 25.F, sample, rng);
            (nan_ufric ? c.ufric : c.wind10) = differential::kNaN;
            const float ctw = math::cos(c.thetaw);
            const float stw = math::sin(c.thetaw);
            const bool testfl = false;
            std::vector<float> lfactor = test::uniform(rng, kLfactorSize, 0.F, 1.F);
            const float ze_in = unit(rng);

            differential::store(m);
            const differential::io::Exit reference = differential::io::run_child([&] {
                const int nlfactor = kLfactorSize;
                const int npwind = model::Swcomm3::mwind;
                const int vector_tau = to_int(c.vector_tau);
                const int true_u10 = to_int(c.true_u10);
                const int testfl_ref = to_int(testfl);
                float ze = ze_in;
                calc_lfactor_explicit_(&ndir, &nf, &nlfactor, &npwind, &c.taux_l, &c.tauy_l,
                                       lfactor.data(), c.s_in.data(), &c.ufric, c3.pwind.data(),
                                       &c3.ddir, grid.spcsig.data(), &c3.frintf, c.cinv.data(),
                                       &c3.grav, &c.wind10, &testfl_ref, grid.spcdir.data(),
                                       &vector_tau, &true_u10, &ctw, &stw, &ze);
                (void)differential::io::reference_flush(6);
                (void)std::fputs((bits(lfactor) + "ZE " + bits(std::span(&ze, 1))).c_str(), stdout);
            });
            const differential::io::Exit port = differential::io::run_child([&] {
                fortran::Io io;
                float ze = ze_in;
                calc_lfactor(
                    m, io, c.taux_l, c.tauy_l,
                    fortran::ArrayView<float, 1>(lfactor.data(), {kLfactorSize}),
                    fortran::ArrayView<const float, 2>(c.s_in.data(), {ndir, nf}), c.ufric,
                    fortran::ArrayView<const float, 1>(c3.pwind.data(), {model::Swcomm3::mwind}),
                    c3.ddir, fortran::ArrayView<const float, 1>(grid.spcsig.data(), {nf}),
                    c3.frintf, fortran::ArrayView<const float, 1>(c.cinv.data(), {nf}), c3.grav,
                    c.wind10, testfl,
                    fortran::ArrayView<const float, 2>(grid.spcdir.data(), {ndir, 6}), c.vector_tau,
                    c.true_u10, ctw, stw, ze);
                (void)io.flush(6);
                (void)std::fputs((bits(lfactor) + "ZE " + bits(std::span(&ze, 1))).c_str(), stdout);
            });

            const auto where = testing::Message()
                               << (nan_ufric ? "NaN u*" : "NaN U10") << ", sample " << sample;
            EXPECT_EQ(port.status, reference.status) << where;
            EXPECT_EQ(port.out, reference.out) << where;
            if (reference.out.find("ZE ") == std::string::npos) {
                ++stopped;
            }
        }
    }
    // The NaN u* cases stop, and the NaN U10 cases return.
    EXPECT_EQ(stopped, 2);
}

}  // namespace
}  // namespace barracuda::swan
