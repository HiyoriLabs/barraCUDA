// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSNL2 against the reference: the explicit quadruplet source term of one
// sweep. The cases cover:
// - spectral grids of 8 to 72 directions, with FAC4WW's offsets, weights and
//   bounds for lambda from 0.05 to 0.45, and RANGE4's direction range;
// - sweeps over the full circle, whose ends are copied around, and over part
//   of it, wrapped or not, reaching the bounds of the work arrays;
// - each frequency's directions within the sweep, beyond it (some twice
//   around the circle), fewer or none, and ISSTOP below MSC;
// - spectra with empty sectors, empty frequencies and signed zeros, so that
//   the source term is zero of either sign, and matrices holding -0;
// - water shallow enough for the 0.5 floor of 0.75*k*d, and deep enough for
//   the -1.E15 floor of the exponent;
// - TESTFL, which stores the term in PLNL4S.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/fac4ww.hpp"
#include "physics/range4.hpp"
#include "physics/swsnl2.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void swsnl2_(const int* iddlow, const int* iddtop, const int* wwint, const float* wwawg,
                        float* ue, float* sa1, const int* isstop, float* sa2, const float* spcsig,
                        const float* snlc1, const float* dal1, const float* dal2, const float* dal3,
                        float* sfnl, const float* dep2, const float* ac2, const float* kmespc,
                        float* redc0, float* redc1, float* imatda, float* imatra,
                        const float* fachfr, float* plnl4s, const int* idcmin, const int* idcmax);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

int uniform_int(std::mt19937& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

// What the arrays hold before SWSNL2 sets or adds to them.
float initial(std::mt19937& rng) {
    const float u = uniform(rng, 0.F, 1.F);
    if (u < 0.05F) {
        return 0.F;
    }
    if (u < 0.1F) {
        return -0.F;
    }
    return uniform(rng, -10.F, 10.F);
}

// The arrays SWSNL2 sets or adds to.
struct Arrays {
    std::vector<float> ue;
    std::vector<float> sa1;
    std::vector<float> sa2;
    std::vector<float> sfnl;
    std::vector<float> redc0;
    std::vector<float> redc1;
    std::vector<float> imatda;
    std::vector<float> imatra;
    std::vector<float> plnl4s;

    std::array<std::vector<float>*, 9> each() {
        return {&ue, &sa1, &sa2, &sfnl, &redc0, &redc1, &imatda, &imatra, &plnl4s};
    }
};

constexpr std::array<const char*, 9> kNames{"UE",    "SA1",    "SA2",    "SFNL",  "REDC0",
                                            "REDC1", "IMATDA", "IMATRA", "PLNL4S"};

// The directions of a sweep, IDDLOW..IDDTOP: the full circle 1..MDC, or part
// of it within the bounds the work arrays allow, now and then reaching them.
std::array<int, 2> sweep(std::mt19937& rng, int sample, int mdc, int reach) {
    const int kind = sample % 6;
    if (kind < 2) {
        return {1, mdc};
    }
    const int lowest = 1 - mdc + 2 * reach;
    const int highest = 2 * mdc - reach;
    const int length = uniform_int(rng, 1, mdc);
    if (kind == 3) {
        if (sample % 4 == 1 && mdc >= 2 * reach) {
            return {1, mdc - 1};
        }
        if (sample % 4 == 3) {
            return {2, mdc};
        }
    }
    if (kind == 4) {
        return {lowest, std::min(lowest + length - 1, highest)};
    }
    if (kind == 5) {
        return {std::max(lowest, highest - length + 1), highest};
    }
    const int iddlow = uniform_int(rng, lowest, std::min(mdc, highest));
    return {iddlow, std::min(iddlow + length - 1, highest)};
}

void check_grid(int msc, int mdc, float flow, float fhigh, int samples) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    m.swcomm4.nptst = 3;
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto bins = static_cast<std::size_t>(mdc);
    const auto nmsc = static_cast<std::size_t>(msc);
    const std::size_t spectrum = bins * nmsc;
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);

    // Values to start the arrays with, drawn once: the C++ side is built for
    // debugging, and drawing every element every sample is slow.
    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    Arrays port_all;
    Arrays reference_all;
    std::string module_difference;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        const bool defaults = sample % 4 == 0;
        c.iquad = 2;
        c.pquad(1) = defaults ? 0.25F : uniform(rng, 0.05F, 0.45F);
        c.pquad(2) = defaults ? 3.E7F : log_uniform(rng, 1.E6F, 1.E8F);
        c.pquad(3) = defaults ? 5.5F : uniform(rng, 0.F, 10.F);
        c.pquad(4) = defaults ? 6.F / 7.F : uniform(rng, 0.F, 1.5F);
        c.pquad(5) = defaults ? -1.25F : uniform(rng, -2.F, -0.1F);
        // A NaN PQUAD(5) in some samples makes the exponent NaN, which
        // MAX(-1.E15,SNLCS3*X) drops.
        if (sample % 13 == 7) {
            c.pquad(5) = differential::kNaN;
        }
        m.swcomm4.testfl = sample % 3 == 1;
        m.swcomm4.iptst = 1 + (sample / 3) % m.swcomm4.nptst;

        // FAC4WW's offsets, weights and bounds, and RANGE4's directions.
        float xis = 0.F;
        float snlc1 = 0.F;
        float dal1 = 0.F;
        float dal2 = 0.F;
        float dal3 = 0.F;
        std::array<int, 24> wwint{};
        std::array<float, 8> wwawg{};
        std::array<float, 8> wwswg{};
        fac4ww(m, io, xis, snlc1, dal1, dal2, dal3, grid.spcsig.data(), wwint.data(), wwawg.data(),
               wwswg.data());
        const int reach = std::max(wwint[1], wwint[3]);
        const std::array<int, 2> directions = sweep(rng, sample, mdc, reach);
        const int iddlow = directions[0];
        const int iddtop = directions[1];
        range4(m, io, wwint.data(), iddlow, iddtop);
        differential::store(m);

        // Each frequency's directions in the sweep, kept where the work
        // arrays reach.
        std::vector<int> idcmin(nmsc);
        std::vector<int> idcmax(nmsc);
        for (std::size_t is = 0; is < nmsc; ++is) {
            int lo = iddlow;
            int hi = iddtop;
            switch (uniform_int(rng, 0, 9)) {
                case 0:
                    lo += uniform_int(rng, 0, 3);
                    hi -= uniform_int(rng, 0, 3);
                    break;
                case 1:
                    lo -= uniform_int(rng, 0, mdc);
                    hi += uniform_int(rng, 0, mdc);
                    break;
                case 2:
                    hi = lo - 1;
                    break;
                default:
                    break;
            }
            idcmin[is] = std::max(lo, 1 - mdc);
            idcmax[is] = std::min(hi, 2 * mdc);
        }
        const int isstop = sample % 5 == 0 ? uniform_int(rng, 0, msc - 1) : msc;

        // The spectrum at KCGRD(1), among others SWSNL2 must not read, with
        // empty sectors and frequencies and signed zeros.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.05F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        if (sample % 7 == 2) {
            const int first = uniform_int(rng, 0, mdc - 1);
            const int count = uniform_int(rng, 1, mdc);
            for (std::size_t is = 0; is < nmsc; ++is) {
                for (int i = 0; i < count; ++i) {
                    point[is * bins + static_cast<std::size_t>((first + i) % mdc)] = 0.F;
                }
            }
        }
        if (sample % 7 == 4) {
            for (std::size_t is = 0; is < nmsc; ++is) {
                if (uniform(rng, 0.F, 1.F) < 0.3F) {
                    std::fill_n(point.begin() + static_cast<std::ptrdiff_t>(is * bins), bins, 0.F);
                }
            }
        }
        if (sample % 13 == 6) {
            std::fill(point.begin(), point.end(), 0.F);
        }
        for (float& value : point) {
            if (value == 0.F && uniform(rng, 0.F, 1.F) < 0.3F) {
                value = -0.F;
            }
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        float depth = log_uniform(rng, 0.1F, 500.F);
        float kmespc = log_uniform(rng, 0.005F, 2.F);
        if (sample % 11 == 3) {
            depth = log_uniform(rng, 1.E16F, 1.E18F);
            kmespc = log_uniform(rng, 0.5F, 2.F);
        }
        // A NaN mean wave number in some samples, which
        // MAX(0.75*DEP2*KMESPC,0.5) drops.
        if (sample % 13 == 5) {
            kmespc = differential::kNaN;
        }
        const std::vector<float> dep2(static_cast<std::size_t>(mcgrd), depth);
        const float pwtail = sample % 2 == 0 ? 4.F : uniform(rng, 2.F, 6.F);
        const float fachfr = 1.F / math::pow(xis, pwtail);

        const std::size_t work = static_cast<std::size_t>(c.msc4ma - c.msc4mi + 1) *
                                 static_cast<std::size_t>(c.mdc4ma - c.mdc4mi + 1);
        Arrays port;
        port.ue.resize(work);
        port.sa1.resize(work);
        port.sa2.resize(work);
        port.sfnl.resize(work);
        port.redc0.resize(spectrum * model::Swcomm3::mreds);
        port.redc1.resize(spectrum * model::Swcomm3::mreds);
        port.imatda.resize(spectrum);
        port.imatra.resize(spectrum);
        port.plnl4s.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array : port.each()) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        Arrays reference = port;

        swsnl2(m, io, iddlow, iddtop, wwint.data(), wwawg.data(), port.ue.data(), port.sa1.data(),
               isstop, port.sa2.data(), grid.spcsig.data(), snlc1, dal1, dal2, dal3,
               port.sfnl.data(), dep2.data(), ac2.data(), kmespc, port.redc0.data(),
               port.redc1.data(), port.imatda.data(), port.imatra.data(), fachfr,
               port.plnl4s.data(), idcmin.data(), idcmax.data());
        swsnl2_(&iddlow, &iddtop, wwint.data(), wwawg.data(), reference.ue.data(),
                reference.sa1.data(), &isstop, reference.sa2.data(), grid.spcsig.data(), &snlc1,
                &dal1, &dal2, &dal3, reference.sfnl.data(), dep2.data(), ac2.data(), &kmespc,
                reference.redc0.data(), reference.redc1.data(), reference.imatda.data(),
                reference.imatra.data(), &fachfr, reference.plnl4s.data(), idcmin.data(),
                idcmax.data());
        for (std::size_t a = 0; a < kNames.size(); ++a) {
            std::vector<float>& to_port = *port_all.each().at(a);
            std::vector<float>& to_reference = *reference_all.each().at(a);
            const std::vector<float>& from_port = *port.each().at(a);
            const std::vector<float>& from_reference = *reference.each().at(a);
            to_port.insert(to_port.end(), from_port.begin(), from_port.end());
            to_reference.insert(to_reference.end(), from_reference.begin(), from_reference.end());
        }

        model::Modules after{};
        differential::load(after);
        const std::vector<std::string> differences = differential::differences(m, after);
        if (!differences.empty() && module_difference.empty()) {
            module_difference = differences.front();
        }
    }
    for (std::size_t a = 0; a < kNames.size(); ++a) {
        EXPECT_EQ(
            differential::mismatches<float>(*port_all.each().at(a), *reference_all.each().at(a)),
            "")
            << kNames.at(a) << ", MSC " << msc << " MDC " << mdc;
    }
    EXPECT_EQ(module_difference, "");
}

TEST(Swsnl2, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F, 300);
    check_grid(24, 72, 0.05F, 0.8F, 150);
    check_grid(10, 8, 0.05F, 0.6F, 300);
    check_grid(40, 18, 0.03F, 2.F, 200);
}

}  // namespace
}  // namespace barracuda::swan
