// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSNL1, SWSNL3, SWSNL4, SWSNL8 and FILNL3 against the reference: the
// discrete interaction approximation with the coefficients of the reference
// FAC4WW and RANGE4 for wave-number ratios lambda of 0.15 to 0.35 on two
// frequency grids, JONSWAP-like seas at depths from 0.5 to 1000 m, the sweep
// ranges SWPSEL makes with and without a current (the full circle, sectors
// that wrap around, narrow sectors it widens and wide ones it turns into the
// full circle), one or three DIA configurations for SWSNL4, work arrays
// that SWSNL8 does not clear, and the test point output; for SWSNL1, also
// the test output of TESTFL at ITEST 110.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/filnl3.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swsnl1.hpp"
#include "physics/swsnl3.hpp"
#include "physics/swsnl4.hpp"
#include "physics/swsnl8.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" {
void fac4ww_(float* xis, float* snlc1, float* dal1, float* dal2, float* dal3, const float* spcsig,
             int* wwint, float* wwawg, float* wwswg);
void range4_(int* wwint, const int* iddlow, const int* iddtop);
void swsnl1_(const int* wwint, const float* wwawg, const float* wwswg, const int* idcmin,
             const int* idcmax, float* ue, float* sa1, float* sa2, float* da1c, float* da1p,
             float* da1m, float* da2c, float* da2p, float* da2m, const float* spcsig,
             const float* snlc1, const float* kmespc, const float* fachfr, const int* isstop,
             const float* dal1, const float* dal2, const float* dal3, float* sfnl, float* dsnl,
             const float* dep2, const float* ac2, float* imatda, float* imatra, float* plnl4s,
             float* plnl4d, const int* iddlow, const int* iddtop, float* redc0, float* redc1);
void swsnl3_(const int* wwint, const float* wwawg, float* ue, float* sa1, float* sa2,
             const float* spcsig, const float* snlc1, const float* dal1, const float* dal2,
             const float* dal3, float* sfnl, const float* dep2, const float* ac2,
             const float* kmespc, float* memnl4, const float* fachfr);
void swsnl4_(const int* wwint, const float* wwawg, const float* spcsig, const float* snlc1,
             const float* dal1, const float* dal2, const float* dal3, const float* dep2,
             const float* ac2, const float* kmespc, float* memnl4, const float* fachfr,
             const int* idia, const int* iter);
void swsnl8_(const int* wwint, float* ue, float* sa1, float* sa2, const float* spcsig,
             const float* snlc1, const float* dal1, const float* dal2, const float* dal3,
             float* sfnl, const float* dep2, const float* ac2, const float* kmespc, float* memnl4,
             const float* fachfr);
void filnl3_(const int* idcmin, const int* idcmax, float* imatra, float* imatda, const float* ac2,
             const float* memnl4, float* plnl4s, const int* isstop, float* redc0, float* redc1);
}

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
constexpr float kLambdas[] = {0.25F, 0.15F, 0.35F};
constexpr int kSamples = 20;
constexpr int kMcgrd = 4;
constexpr int kNptst = 3;
constexpr std::size_t kMreds = model::Swcomm3::mreds;

// SWINIT's constants, SSFILL's spectral grid, SWAN's default DIA coefficients
// PQUAD, MCGRD grid points and NPTST test points.
test::SpectralGrid quad_grid(model::Modules& m, const GridSpec& spec, int iquad) {
    const test::SpectralGrid grid =
        test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
    auto& c3 = m.swcomm3;
    c3.iquad = iquad;
    c3.pquad(1) = 0.25F;
    c3.pquad(2) = 3.E7F;
    c3.pquad(3) = 5.5F;
    c3.pquad(4) = 0.833F;
    c3.pquad(5) = -1.25F;
    c3.mcgrd = kMcgrd;
    m.swcomm4.nptst = kNptst;
    return grid;
}

// The interaction coefficients FAC4WW computes for PQUAD(1).
struct Dia {
    float xis = 0.F;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    std::vector<int> wwint = std::vector<int>(24);
    std::vector<float> wwawg = std::vector<float>(8);
    std::vector<float> wwswg = std::vector<float>(8);

    // MAX(IDM1,IDP1): how far the interacting directions reach.
    [[nodiscard]] int reach() const { return std::max(wwint[3], wwint[1]); }
};

// The reference FAC4WW, whose array bounds MSC4MI to MDC4MA and AF11 go into
// m as well.
Dia fac4ww(model::Modules& m, const test::SpectralGrid& grid) {
    Dia dia;
    differential::store(m);
    fac4ww_(&dia.xis, &dia.snlc1, &dia.dal1, &dia.dal2, &dia.dal3, grid.spcsig.data(),
            dia.wwint.data(), dia.wwawg.data(), dia.wwswg.data());
    differential::load(m);
    return dia;
}

// The size of a work array over (MSC4MI:MSC4MA,MDC4MI:MDC4MA).
std::size_t work_size(const model::Modules& m) {
    const auto& c3 = m.swcomm3;
    return static_cast<std::size_t>(c3.msc4ma - c3.msc4mi + 1) *
           static_cast<std::size_t>(c3.mdc4ma - c3.mdc4mi + 1);
}

// AC2(MDC,MSC,MCGRD) with a JONSWAP-like sea at each grid point, the depths
// DEP2(MCGRD) with depth at the current point KCGRD(1), and a mean wave
// number KMESPC near the wave number of the peak there, NaN in the last
// sample, which MAX(0.75*DEP2*KMESPC,0.5) drops.
struct Sea {
    std::vector<float> ac2;
    std::vector<float> dep2;
    float kmespc = 0.F;
};

Sea sea(const model::Modules& m, const test::SpectralGrid& grid, const std::vector<float>& kwave,
        float depth, int sample, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto& c3 = m.swcomm3;
    Sea result;
    float fpeak = 0.F;
    for (int ic = 1; ic <= c3.mcgrd; ++ic) {
        const bool here = ic == c3.kcgrd(1);
        const float d = here ? depth : depth * (0.5F + unit(rng));
        const float hs = std::min(0.05F + 8.F * unit(rng) * unit(rng), 0.6F * d);
        const float fp = 0.06F + 0.24F * unit(rng);
        const std::vector<float> spectrum =
            test::jonswap(m, grid, hs, fp, c3.pi2 * unit(rng), 1.F + 9.F * unit(rng), rng);
        result.ac2.insert(result.ac2.end(), spectrum.begin(), spectrum.end());
        result.dep2.push_back(d);
        if (here) {
            fpeak = fp;
        }
    }
    const float bins = math::log(c3.pi2 * fpeak / c3.slow) / c3.frintf;
    const auto peak = static_cast<std::size_t>(
        std::clamp(std::lround(bins), 0L, static_cast<long>(grid.msc - 1)));
    result.kmespc = kwave[peak] * (0.8F + 0.5F * unit(rng));
    if (sample == kSamples - 1) {
        result.kmespc = differential::kNaN;
    }
    return result;
}

// IMATDA(MDC,MSC), IMATRA(MDC,MSC), PLNL4S(MDC,MSC,NPTST),
// PLNL4D(MDC,MSC,NPTST), REDC0(MDC,MSC,MREDS) and REDC1(MDC,MSC,MREDS).
struct Equations {
    std::vector<float> imatda;
    std::vector<float> imatra;
    std::vector<float> plnl4s;
    std::vector<float> plnl4d;
    std::vector<float> redc0;
    std::vector<float> redc1;
};

Equations equations(std::mt19937& rng, const test::SpectralGrid& grid) {
    const auto n = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc);
    const auto nptst = static_cast<std::size_t>(kNptst);
    return {test::uniform(rng, n, 0.F, 1.E-3F),
            test::uniform(rng, n, -1.E-3F, 1.E-3F),
            test::uniform(rng, n * nptst, -1.E-3F, 1.E-3F),
            test::uniform(rng, n * nptst, -1.E-3F, 1.E-3F),
            test::uniform(rng, n * kMreds, 0.F, 1.E-3F),
            test::uniform(rng, n * kMreds, 0.F, 1.E-3F)};
}

void expect_same(const Equations& port, const Equations& ref, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "") << "IMATDA, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "") << "IMATRA, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.plnl4s, ref.plnl4s), "") << "PLNL4S, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.plnl4d, ref.plnl4d), "") << "PLNL4D, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.redc0, ref.redc0), "") << "REDC0, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.redc1, ref.redc1), "") << "REDC1, " << where;
}

// Work arrays over (MSC4MI:MSC4MA,MDC4MI:MDC4MA) with stale values from an
// earlier grid point.
template <std::size_t N>
struct Work {
    std::array<std::vector<float>, N> arrays;
    float* operator[](std::size_t i) { return arrays.at(i).data(); }
};

template <std::size_t N>
Work<N> work(std::mt19937& rng, const model::Modules& m) {
    Work<N> result;
    for (std::vector<float>& a : result.arrays) {
        a = test::uniform(rng, work_size(m), 0.F, 1.F);
    }
    return result;
}

template <std::size_t N>
void expect_same(const Work<N>& port, const Work<N>& ref, const std::array<const char*, N>& names,
                 const testing::Message& where) {
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_EQ(differential::mismatches<float>(port.arrays.at(i), ref.arrays.at(i)), "")
            << names.at(i) << ", " << where;
    }
}

void expect_modules_unchanged(const model::Modules& m, const testing::Message& where) {
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
}

// The module variables that vary between samples: the proportionality
// coefficient PQUAD(2), the current grid point KCGRD(1), and TESTFL with the
// test point IPTST.
void vary(model::Modules& m, int sample, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> point(1, kMcgrd);
    std::uniform_int_distribution<int> test_point(1, kNptst);
    m.swcomm3.pquad(2) = 2.E7F + 2.E7F * unit(rng);
    // A NaN PQUAD(5) in the sample before the last makes the exponent NaN,
    // which MAX(-1.E15,SNLCS3*X) drops.
    m.swcomm3.pquad(5) = sample == kSamples - 2 ? differential::kNaN : -1.25F;
    m.swcomm3.kcgrd(1) = point(rng);
    m.swcomm4.testfl = (sample & 1) != 0;
    m.swcomm4.iptst = test_point(rng);
}

// SOURCE's FACHFR = 1/XIS**PWTAIL(1) for a tail power of 4 or 5.
float fachfr(const Dia& dia, int sample) {
    return 1.F / math::pow(dia.xis, (sample & 2) != 0 ? 4.F : 5.F);
}

// Whether SWSNL1 to SWSNL8 limit X = 0.75*DEP2*KMESPC to 0.5.
bool shallow(const model::Modules& m, const Sea& s) {
    const auto kc = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);
    return 0.75F * s.dep2[kc] * s.kmespc < 0.5F;
}

constexpr std::array<const char*, 11> kNames1 = {"UE",   "SA1",  "SA2",  "DA1C", "DA1P", "DA1M",
                                                 "DA2C", "DA2P", "DA2M", "SFNL", "DSNL"};
constexpr std::array<const char*, 4> kNames3 = {"UE", "SA1", "SA2", "SFNL"};

TEST(Swsnl1, MatchesReference) {
    std::mt19937 rng(686);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int percir = 0;
    int sector = 0;
    int widened = 0;
    int reset = 0;
    int clamped = 0;
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(47, "swsnl1_test", "matches");
    int printed = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io& io = print.io();
        m.ocpcomm4.printf = 47;
        m.ocpcomm4.prtest = 47;
        const test::SpectralGrid grid = quad_grid(m, spec, 1);
        const int mdc = grid.mdc;
        std::uniform_int_distribution<int> stop(1, grid.msc);
        for (const float lambda : kLambdas) {
            m.swcomm3.pquad(1) = lambda;
            const Dia dia = fac4ww(m, grid);
            Work<11> port_work = work<11>(rng, m);
            Work<11> ref_work = port_work;
            for (const float depth : kDepths) {
                const test::Dispersion waves = test::dispersion(m, io, grid, {depth});
                for (int sample = 0; sample < kSamples; ++sample) {
                    vary(m, sample, rng);
                    m.ocpcomm4.itest = sample == 3 ? 110 : 0;
                    const float tail = fachfr(dia, sample);
                    const Sea s = sea(m, grid, waves.kwave, depth, sample, rng);
                    test::Directions dirs;
                    do {
                        dirs = test::directions(mdc, grid.msc, sample % 5, rng);
                    } while (dirs.iddlow > dirs.iddtop ||
                             (!(dirs.iddlow == 1 && dirs.iddtop == mdc) &&
                              dirs.iddlow < 1 - mdc + 2 * dia.reach()));
                    const int isstop = stop(rng);
                    Equations port = equations(rng, grid);
                    Equations ref = port;
                    std::vector<int> wwint = dia.wwint;

                    differential::store(m);
                    range4_(wwint.data(), &dirs.iddlow, &dirs.iddtop);
                    // RANGE4's own test output, which only the reference writes.
                    (void)print.appended();
                    swsnl1(m, io, wwint.data(), dia.wwawg.data(), dia.wwswg.data(),
                           dirs.sweep.idcmin.data(), dirs.sweep.idcmax.data(), port_work[0],
                           port_work[1], port_work[2], port_work[3], port_work[4], port_work[5],
                           port_work[6], port_work[7], port_work[8], grid.spcsig.data(), dia.snlc1,
                           s.kmespc, tail, isstop, dia.dal1, dia.dal2, dia.dal3, port_work[9],
                           port_work[10], s.dep2.data(), s.ac2.data(), port.imatda.data(),
                           port.imatra.data(), port.plnl4s.data(), port.plnl4d.data(), dirs.iddlow,
                           dirs.iddtop, port.redc0.data(), port.redc1.data());
                    swsnl1_(wwint.data(), dia.wwawg.data(), dia.wwswg.data(),
                            dirs.sweep.idcmin.data(), dirs.sweep.idcmax.data(), ref_work[0],
                            ref_work[1], ref_work[2], ref_work[3], ref_work[4], ref_work[5],
                            ref_work[6], ref_work[7], ref_work[8], grid.spcsig.data(), &dia.snlc1,
                            &s.kmespc, &tail, &isstop, &dia.dal1, &dia.dal2, &dia.dal3, ref_work[9],
                            ref_work[10], s.dep2.data(), s.ac2.data(), ref.imatda.data(),
                            ref.imatra.data(), ref.plnl4s.data(), ref.plnl4d.data(), &dirs.iddlow,
                            &dirs.iddtop, ref.redc0.data(), ref.redc1.data());

                    const auto where = testing::Message()
                                       << "grid " << mdc << "x" << grid.msc << ", lambda " << lambda
                                       << ", depth " << depth << ", sample " << sample
                                       << ", IDDLOW " << dirs.iddlow << ", IDDTOP " << dirs.iddtop;
                    expect_same(port, ref, where);
                    expect_same(port_work, ref_work, kNames1, where);
                    expect_modules_unchanged(m, where);
                    const auto [port_text, reference_text] = print.appended();
                    EXPECT_EQ(port_text, reference_text) << where;
                    printed += port_text.empty() ? 0 : 1;
                    const bool full = dirs.iddlow == 1 && dirs.iddtop == mdc;
                    percir += full ? 1 : 0;
                    sector += full ? 0 : 1;
                    widened += dirs.widened ? 1 : 0;
                    reset += dirs.reset ? 1 : 0;
                    clamped += shallow(m, s) ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(percir, 150);
    EXPECT_GT(sector, 150);
    EXPECT_GT(printed, 0);
    EXPECT_GT(widened, 30);
    EXPECT_GT(reset, 30);
    EXPECT_GT(clamped, 30);
}

// SWSNL3 (IQUAD = 3) and SWSNL8 (IQUAD = 8), which share their arguments
// apart from WWAWG.
template <typename Port, typename Reference>
void check_full_circle(int iquad, unsigned seed, Port port_call, Reference ref_call) {
    std::mt19937 rng(seed);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int clamped = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = quad_grid(m, spec, iquad);
        const auto size = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc) *
                          static_cast<std::size_t>(kMcgrd);
        for (const float lambda : kLambdas) {
            m.swcomm3.pquad(1) = lambda;
            const Dia dia = fac4ww(m, grid);
            // SWSNL8 clears none of them; they carry over between samples.
            Work<4> port_work = work<4>(rng, m);
            Work<4> ref_work = port_work;
            for (const float depth : kDepths) {
                const test::Dispersion waves = test::dispersion(m, io, grid, {depth});
                for (int sample = 0; sample < kSamples; ++sample) {
                    vary(m, sample, rng);
                    const float tail = fachfr(dia, sample);
                    const Sea s = sea(m, grid, waves.kwave, depth, sample, rng);
                    std::vector<float> memnl4 = test::uniform(rng, size, -1.E-3F, 1.E-3F);
                    std::vector<float> memnl4_ref = memnl4;
                    std::vector<int> wwint = dia.wwint;
                    const int iddlow = 1;
                    const int iddtop = grid.mdc;

                    differential::store(m);
                    range4_(wwint.data(), &iddlow, &iddtop);
                    port_call(m, io, wwint, dia, port_work, grid, s, tail, memnl4);
                    ref_call(wwint, dia, ref_work, grid, s, tail, memnl4_ref);

                    const auto where = testing::Message()
                                       << "grid " << grid.mdc << "x" << grid.msc << ", lambda "
                                       << lambda << ", depth " << depth << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(memnl4, memnl4_ref), "")
                        << "MEMNL4, " << where;
                    expect_same(port_work, ref_work, kNames3, where);
                    expect_modules_unchanged(m, where);
                    clamped += shallow(m, s) ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(clamped, 30);
}

TEST(Swsnl3, MatchesReference) {
    check_full_circle(
        3, 1586,
        [](model::Modules& m, fortran::Io& io, const std::vector<int>& wwint, const Dia& dia,
           Work<4>& w, const test::SpectralGrid& grid, const Sea& s, float tail,
           std::vector<float>& memnl4) {
            swsnl3(m, io, wwint.data(), dia.wwawg.data(), w[0], w[1], w[2], grid.spcsig.data(),
                   dia.snlc1, dia.dal1, dia.dal2, dia.dal3, w[3], s.dep2.data(), s.ac2.data(),
                   s.kmespc, memnl4.data(), tail);
        },
        [](const std::vector<int>& wwint, const Dia& dia, Work<4>& w,
           const test::SpectralGrid& grid, const Sea& s, float tail, std::vector<float>& memnl4) {
            swsnl3_(wwint.data(), dia.wwawg.data(), w[0], w[1], w[2], grid.spcsig.data(),
                    &dia.snlc1, &dia.dal1, &dia.dal2, &dia.dal3, w[3], s.dep2.data(), s.ac2.data(),
                    &s.kmespc, memnl4.data(), &tail);
        });
}

TEST(Swsnl8, MatchesReference) {
    check_full_circle(
        8, 2382,
        [](model::Modules& m, fortran::Io& io, const std::vector<int>& wwint, const Dia& dia,
           Work<4>& w, const test::SpectralGrid& grid, const Sea& s, float tail,
           std::vector<float>& memnl4) {
            swsnl8(m, io, wwint.data(), w[0], w[1], w[2], grid.spcsig.data(), dia.snlc1, dia.dal1,
                   dia.dal2, dia.dal3, w[3], s.dep2.data(), s.ac2.data(), s.kmespc, memnl4.data(),
                   tail);
        },
        [](const std::vector<int>& wwint, const Dia& dia, Work<4>& w,
           const test::SpectralGrid& grid, const Sea& s, float tail, std::vector<float>& memnl4) {
            swsnl8_(wwint.data(), w[0], w[1], w[2], grid.spcsig.data(), &dia.snlc1, &dia.dal1,
                    &dia.dal2, &dia.dal3, w[3], s.dep2.data(), s.ac2.data(), &s.kmespc,
                    memnl4.data(), &tail);
        });
}

// The multiple DIA of SWSNL4 (IQUAD = 4): per configuration IDIA, SOURCE sets
// PQUAD(1) to LAMBDA(IDIA) and calls FAC4WW and RANGE4 before SWSNL4, which
// sets MEMNL4 for the first configuration and adds to it for the others.
TEST(Swsnl4, MatchesReference) {
    std::mt19937 rng(1977);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::vector<std::vector<float>> lambdas = {{0.25F}, {0.126F, 0.237F, 0.32F}};
    int clamped = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = quad_grid(m, spec, 4);
        auto& snl4 = m.m_snl4;
        const auto size = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc) *
                          static_cast<std::size_t>(kMcgrd);
        for (const std::vector<float>& lambda : lambdas) {
            const int mdia = static_cast<int>(lambda.size());
            snl4.mdia = mdia;
            snl4.lambda.allocate({mdia});
            snl4.cnl4_1.allocate({mdia});
            snl4.cnl4_2.allocate({mdia});
            for (const float depth : kDepths) {
                const test::Dispersion waves = test::dispersion(m, io, grid, {depth});
                for (int sample = 0; sample < kSamples; ++sample) {
                    for (int idia = 1; idia <= mdia; ++idia) {
                        snl4.lambda(idia) = lambda[static_cast<std::size_t>(idia - 1)];
                        snl4.cnl4_1(idia) = 1.E7F + 5.E7F * unit(rng);
                        snl4.cnl4_2(idia) = 1.E7F + 5.E7F * unit(rng);
                    }
                    const int iter = 1 + (sample & 3);
                    vary(m, sample, rng);
                    const Sea s = sea(m, grid, waves.kwave, depth, sample, rng);
                    std::vector<float> memnl4 = test::uniform(rng, size, -1.E-3F, 1.E-3F);
                    std::vector<float> memnl4_ref = memnl4;
                    for (int idia = 1; idia <= mdia; ++idia) {
                        m.swcomm3.pquad(1) = snl4.lambda(idia);
                        Dia dia = fac4ww(m, grid);
                        const float tail = fachfr(dia, sample);
                        const int iddlow = 1;
                        const int iddtop = grid.mdc;
                        range4_(dia.wwint.data(), &iddlow, &iddtop);

                        differential::store(m);
                        swsnl4(m, io, dia.wwint.data(), dia.wwawg.data(), grid.spcsig.data(),
                               dia.snlc1, dia.dal1, dia.dal2, dia.dal3, s.dep2.data(), s.ac2.data(),
                               s.kmespc, memnl4.data(), tail, idia, iter);
                        swsnl4_(dia.wwint.data(), dia.wwawg.data(), grid.spcsig.data(), &dia.snlc1,
                                &dia.dal1, &dia.dal2, &dia.dal3, s.dep2.data(), s.ac2.data(),
                                &s.kmespc, memnl4_ref.data(), &tail, &idia, &iter);

                        const auto where = testing::Message()
                                           << "grid " << grid.mdc << "x" << grid.msc << ", MDIA "
                                           << mdia << ", IDIA " << idia << ", depth " << depth
                                           << ", sample " << sample;
                        EXPECT_EQ(differential::mismatches<float>(memnl4, memnl4_ref), "")
                            << "MEMNL4, " << where;
                        expect_modules_unchanged(m, where);
                    }
                    clamped += shallow(m, s) ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(clamped, 10);
}

// FILNL3 with source terms of either sign and zero, and action densities
// down to zero, below the floor of 1E-18.
TEST(Filnl3, MatchesReference) {
    std::mt19937 rng(2670);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> point(1, kMcgrd);
    std::uniform_int_distribution<int> test_point(1, kNptst);
    int positive = 0;
    int other = 0;
    int floored = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = quad_grid(m, spec, 3);
        const auto size = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc) *
                          static_cast<std::size_t>(kMcgrd);
        std::uniform_int_distribution<int> stop(0, grid.msc);
        for (int sample = 0; sample < 4 * kSamples; ++sample) {
            m.swcomm3.kcgrd(1) = point(rng);
            m.swcomm4.testfl = (sample & 1) != 0;
            m.swcomm4.iptst = test_point(rng);
            std::vector<float> ac2 = test::uniform(rng, size, 0.F, 10.F);
            std::vector<float> memnl4 = test::uniform(rng, size, -1.E-3F, 1.E-3F);
            for (std::size_t i = 0; i < size; ++i) {
                const float u = unit(rng);
                if (u < 0.05F) {
                    ac2[i] = 0.F;
                } else if (u < 0.1F) {
                    ac2[i] = 1.E-20F * unit(rng);
                } else if (u < 0.15F) {
                    memnl4[i] = 0.F;
                } else if (u < 0.2F) {
                    memnl4[i] = -0.F;
                } else if (u < 0.22F && sample % 4 == 3) {
                    // A NaN density, which MAX(1.E-18,AC2(ID,IS,KCGRD(1)))
                    // drops where the term is not positive.
                    ac2[i] = differential::kNaN;
                }
            }
            const test::Sweep sweep = test::sweep(grid.mdc, grid.msc, rng);
            const int isstop = stop(rng);
            Equations port = equations(rng, grid);
            Equations ref = port;

            differential::store(m);
            filnl3(m, io, sweep.idcmin.data(), sweep.idcmax.data(), port.imatra.data(),
                   port.imatda.data(), ac2.data(), memnl4.data(), port.plnl4s.data(), isstop,
                   port.redc0.data(), port.redc1.data());
            filnl3_(sweep.idcmin.data(), sweep.idcmax.data(), ref.imatra.data(), ref.imatda.data(),
                    ac2.data(), memnl4.data(), ref.plnl4s.data(), &isstop, ref.redc0.data(),
                    ref.redc1.data());

            const auto where = testing::Message()
                               << "grid " << grid.mdc << "x" << grid.msc << ", sample " << sample;
            expect_same(port, ref, where);
            expect_modules_unchanged(m, where);
            const int mdc = grid.mdc;
            const int offset = (m.swcomm3.kcgrd(1) - 1) * mdc * grid.msc;
            for (int is = 1; is <= isstop; ++is) {
                const auto i = static_cast<std::size_t>(is - 1);
                for (int iddum = sweep.idcmin[i]; iddum <= sweep.idcmax[i]; ++iddum) {
                    const int index = offset + ((iddum - 1 + mdc) % mdc) + mdc * (is - 1);
                    const auto at = static_cast<std::size_t>(index);
                    positive += memnl4[at] > 0.F ? 1 : 0;
                    other += memnl4[at] > 0.F ? 0 : 1;
                    floored += memnl4[at] <= 0.F && ac2[at] < 1.E-18F ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(positive, 1000);
    EXPECT_GT(other, 1000);
    EXPECT_GT(floored, 100);
}

}  // namespace
}  // namespace barracuda::swan
