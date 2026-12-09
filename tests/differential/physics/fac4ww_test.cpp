// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FAC4WW against the reference: the weights and offsets of the Discrete
// Interaction Approximation for the quadruplets. The cases cover:
// - spectral grids of 4 to 60 frequencies, geometric as SWAN makes them and
//   jittered, with 4 to 72 directions on the full circle or on sectors;
// - lambda = PQUAD(1) from 0.02 to 0.48, and gravity around 9.81;
// - ties between the weights, which decide the grid points nearest each
//   interacting wavenumber: frequency ratios of which 1+lambda or 1-lambda
//   is a power, and direction steps that divide the interaction angles into
//   whole or half steps;
// - frequency weights exactly 0.5, or just below 0 where rounding puts
//   1+lambda or 1-lambda just outside its two frequencies, with direction
//   weights below, at and above 0.5;
// - AF11 allocated beforehand with other bounds, or not allocated.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/fac4ww.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void fac4ww_(float* xis, float* snlc1, float* dal1, float* dal2, float* dal3,
                        const float* spcsig, int* wwint, float* wwawg, float* wwswg);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// One call: the frequencies, MDC, DDIR, lambda and gravity.
struct Case {
    std::vector<float> spcsig;
    int mdc{};
    float ddir{};
    float lambda{};
    float grav{};
};

// The outputs of both sides over all calls, and the first module variable
// that differed after any call.
struct Results {
    std::vector<float> port;
    std::vector<float> reference;
    std::vector<int> port_ints;
    std::vector<int> reference_ints;
    std::string module_difference;
};

// The interaction angles DELTH3 and DELTH4 FAC4WW works out for lambda, in
// the same order.
std::array<float, 2> angles(float lambda) {
    const float lamm2 = (1.F - lambda) * (1.F - lambda);
    const float lamp2 = (1.F + lambda) * (1.F + lambda);
    const float delth3 = math::acos(((lamm2 * lamm2 + 4.F) - lamp2 * lamp2) / (4.F * lamm2));
    const float delth4 = math::asin(-((math::sin(delth3) * lamm2) / lamp2));
    return {delth3, delth4};
}

// A direction step that divides the angle into exactly `steps` steps, or the
// nearest float to angle/steps if no step near it does.
float step_for(float angle, float steps) {
    const float guess = std::abs(angle) / steps;
    float up = guess;
    float down = guess;
    for (int i = 0; i < 64; ++i) {
        for (const float ddir : {up, down}) {
            if (std::abs(angle / ddir) == steps) {
                return ddir;
            }
        }
        up = std::nextafter(up, 1.E30F);
        down = std::nextafter(down, 0.F);
    }
    return guess;
}

// Frequencies with SPCSIG(MSC2)/SPCSIG(MSC1) exactly the ratio, the others
// spaced by it around them.
std::vector<float> grid_with_ratio(int msc, float ratio) {
    const int msc2 = msc / 2;
    const int msc1 = msc2 - 1;
    std::vector<float> spcsig(static_cast<std::size_t>(msc));
    spcsig[static_cast<std::size_t>(msc1 - 1)] = 0.5F;
    spcsig[static_cast<std::size_t>(msc2 - 1)] = 0.5F * ratio;
    for (int is = msc2 + 1; is <= msc; ++is) {
        spcsig[static_cast<std::size_t>(is - 1)] = spcsig[static_cast<std::size_t>(is - 2)] * ratio;
    }
    for (int is = msc1 - 1; is >= 1; --is) {
        spcsig[static_cast<std::size_t>(is - 1)] = spcsig[static_cast<std::size_t>(is)] / ratio;
    }
    return spcsig;
}

// The frequency weights WISP and WISM FAC4WW works out for the ratio and
// lambda, in the same order.
std::array<float, 2> frequency_weights(float xis, float lambda) {
    const float xisln = math::log(xis);
    const int isp = static_cast<int>(math::log(1.F + lambda) / xisln);
    const float wisp = ((1.F + lambda) - fortran::powi(xis, isp)) /
                       (fortran::powi(xis, isp + 1) - fortran::powi(xis, isp));
    const int ism = static_cast<int>(math::log(1.F - lambda) / xisln);
    const float wism = (fortran::powi(xis, ism) - (1.F - lambda)) /
                       (fortran::powi(xis, ism) - fortran::powi(xis, ism - 1));
    return {wisp, wism};
}

// A lambda within 20 floats of the target at which frequency weight `which`
// (0 WISP, 1 WISM) is exactly 0.5, or below 0 if not `half`; 0 if none is.
float lambda_near(float xis, float target, std::size_t which, bool half) {
    float lambda = target;
    for (int i = 0; i < 20; ++i) {
        lambda = std::nextafter(lambda, 0.F);
    }
    for (int i = 0; i <= 40; ++i) {
        const float weight = frequency_weights(xis, lambda).at(which);
        if (half ? weight == 0.5F : weight < 0.F) {
            return lambda;
        }
        lambda = std::nextafter(lambda, 1.F);
    }
    return 0.F;
}

void check(model::Modules& m, fortran::Io& io, std::mt19937& rng, const Case& k, Results& r) {
    model::Swcomm3& c = m.swcomm3;
    c.msc = static_cast<int>(k.spcsig.size());
    c.mdc = k.mdc;
    c.ddir = k.ddir;
    c.pquad(1) = k.lambda;
    c.grav = k.grav;
    c.ixcgrd(1) = 7;
    c.iycgrd(1) = 9;
    fortran::Array<float, 1>& af11 = m.m_snl4.af11;
    if (af11.allocated()) {
        af11.deallocate();
    }
    if (uniform(rng, 0.F, 1.F) < 0.5F) {
        const int lo = std::uniform_int_distribution<int>(-5, 1)(rng);
        const int hi = lo + std::uniform_int_distribution<int>(0, 80)(rng);
        af11.allocate({fortran::Bounds(lo, hi)});
        for (int i = lo; i <= hi; ++i) {
            af11(i) = uniform(rng, -1.F, 1.F);
        }
    }
    differential::store(m);

    std::array<float, 5> port{-1.F, -1.F, -1.F, -1.F, -1.F};
    std::array<float, 5> reference = port;
    std::array<int, 24> port_wwint{};
    port_wwint.fill(-99);
    std::array<int, 24> reference_wwint = port_wwint;
    std::array<float, 16> port_weights{};
    port_weights.fill(-1.F);
    std::array<float, 16> reference_weights = port_weights;
    fac4ww(m, io, port[0], port[1], port[2], port[3], port[4], k.spcsig.data(), port_wwint.data(),
           port_weights.data(), port_weights.data() + 8);
    fac4ww_(&reference[0], &reference[1], &reference[2], &reference[3], &reference[4],
            k.spcsig.data(), reference_wwint.data(), reference_weights.data(),
            reference_weights.data() + 8);
    r.port.insert(r.port.end(), port.begin(), port.end());
    r.port.insert(r.port.end(), port_weights.begin(), port_weights.end());
    r.reference.insert(r.reference.end(), reference.begin(), reference.end());
    r.reference.insert(r.reference.end(), reference_weights.begin(), reference_weights.end());
    r.port_ints.insert(r.port_ints.end(), port_wwint.begin(), port_wwint.end());
    r.reference_ints.insert(r.reference_ints.end(), reference_wwint.begin(), reference_wwint.end());

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    if (!differences.empty() && r.module_difference.empty()) {
        r.module_difference = "MSC " + std::to_string(c.msc) + " MDC " + std::to_string(c.mdc) +
                              ": " + differences.front();
    }
}

TEST(Fac4ww, MatchesReference) {
    model::Modules m{};
    physics_test::set_constants(m);
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Results r;

    // Grids as SWAN makes them, some jittered.
    for (int sample = 0; sample < 400; ++sample) {
        const int msc = std::uniform_int_distribution<int>(4, 60)(rng);
        const int mdc = std::uniform_int_distribution<int>(4, 72)(rng);
        const bool full_circle = sample % 3 != 0;
        const float width = full_circle ? 360.F : uniform(rng, 30.F, 270.F);
        const float dir1 = uniform(rng, -180.F, 180.F);
        const float flow = log_uniform(rng, 0.02F, 0.1F);
        const float fhigh = log_uniform(rng, 0.3F, 2.F);
        physics_test::SpectralGrid grid =
            physics_test::spectral_grid(m, msc, mdc, flow, fhigh, full_circle, dir1, dir1 + width);
        if (sample % 4 == 1) {
            for (std::size_t is = 1; is < grid.spcsig.size(); ++is) {
                const float step = grid.spcsig[is] - grid.spcsig[is - 1];
                grid.spcsig[is] += step * uniform(rng, -0.3F, 0.3F);
            }
        }
        Case k;
        k.spcsig = grid.spcsig;
        k.mdc = mdc;
        k.ddir = m.swcomm3.ddir;
        k.lambda = uniform(rng, 0.02F, 0.48F);
        k.grav = sample % 5 == 0 ? uniform(rng, 9.7F, 9.9F) : 9.81F;
        check(m, io, rng, k, r);
    }

    // Ties: 1+lambda or 1-lambda a power of the frequency ratio, and
    // direction steps dividing the angles into whole or half steps.
    for (const float ratio : {1.0625F, 1.125F, 1.25F, 1.5F}) {
        for (const int power : {1, 2, 3}) {
            const float rise = fortran::powi(ratio, power);
            for (const float lambda : {rise - 1.F, 1.F - 1.F / rise}) {
                if (!(lambda > 0.F && lambda < 0.49F)) {
                    continue;
                }
                const std::array<float, 2> angle = angles(lambda);
                for (const float steps : {0.F, 1.F, 1.5F, 2.F, 2.5F}) {
                    for (const int which : {0, 1}) {
                        Case k;
                        k.spcsig =
                            grid_with_ratio(std::uniform_int_distribution<int>(4, 40)(rng), ratio);
                        k.mdc = std::uniform_int_distribution<int>(4, 72)(rng);
                        k.ddir = steps == 0.F
                                     ? m.swcomm3.pi2 / static_cast<float>(k.mdc)
                                     : step_for(angle.at(static_cast<std::size_t>(which)), steps);
                        k.lambda = lambda;
                        k.grav = 9.81F;
                        check(m, io, rng, k, r);
                    }
                }
            }
        }
    }

    // Frequency weights exactly 0.5, or just below 0 where rounding puts
    // 1+lambda or 1-lambda just outside the two frequencies it lies between:
    // lambdas near where it is halfway between two powers of the ratio, or
    // one, with the direction weight of the same wavenumber below, at and
    // above 0.5.
    std::array<int, 4> ties{};
    for (int step = 1; step <= 150; ++step) {
        const float ratio = 1.F + static_cast<float>(step) / 1000.F;
        std::array<bool, 4> found{};
        for (int n = 0;; ++n) {
            const float p = fortran::powi(ratio, n);
            const float q = fortran::powi(ratio, n + 1);
            const float pm = fortran::powi(ratio, -n);
            const float qm = fortran::powi(ratio, -n - 1);
            if (p - 1.F > 0.48F && 1.F - pm > 0.48F) {
                break;
            }
            const std::array<float, 4> targets{(p + (q - p) * 0.5F) - 1.F, p - 1.F,
                                               1.F - (pm - (pm - qm) * 0.5F), 1.F - pm};
            for (std::size_t kind = 0; kind < targets.size(); ++kind) {
                const float target = targets.at(kind);
                if (found.at(kind) || !(target >= 0.02F && target <= 0.48F)) {
                    continue;
                }
                const float lambda = lambda_near(ratio, target, kind / 2, kind % 2 == 0);
                if (lambda == 0.F) {
                    continue;
                }
                found.at(kind) = true;
                ++ties.at(kind);
                const float angle = angles(lambda).at(kind < 2 ? 1 : 0);
                for (const float steps : {1.25F, 1.5F, 1.75F}) {
                    Case k;
                    k.spcsig =
                        grid_with_ratio(std::uniform_int_distribution<int>(4, 40)(rng), ratio);
                    k.mdc = std::uniform_int_distribution<int>(4, 72)(rng);
                    k.ddir = step_for(angle, steps);
                    k.lambda = lambda;
                    k.grav = 9.81F;
                    check(m, io, rng, k, r);
                }
            }
        }
    }
    EXPECT_TRUE(std::all_of(ties.begin(), ties.end(), [](int count) { return count > 0; }));

    EXPECT_EQ(differential::mismatches<float>(r.port, r.reference), "");
    EXPECT_EQ(differential::mismatches<int>(r.port_ints, r.reference_ints), "");
    EXPECT_EQ(r.module_difference, "");
}

}  // namespace
}  // namespace barracuda::swan
