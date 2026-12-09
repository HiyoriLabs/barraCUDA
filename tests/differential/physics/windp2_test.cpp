// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WINDP2 against the reference: the wind-sea energy of the second-generation
// model. The Pierson-Moskowitz frequency puts the start of the integral at
// the lowest frequency, anywhere above it, beyond the highest, where only the
// last frequency and the tail are left, and exactly on a frequency's lower
// bound, which belongs to the bin below. Wind sectors may wrap around, be
// empty or count directions twice, and action densities include zeros and
// negative values. One sample in ten writes the test output of TESTFL at
// ITEST 70.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/windp2.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void windp2_(const int* idwmin, const int* idwmax, const float* sigpkd, const float* fpm,
                        float* etotw, const float* ac2, const float* spcsig, const float* wind10);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// A Pierson-Moskowitz frequency for which 0.7*FPM is exactly the lower bound
// FRINTH*SIG of the frequency sig, or else a nearby one.
float on_bound(const model::Modules& m, float sig) {
    const float bound = m.swcomm3.frinth * sig;
    float fpm = bound / 0.7F;
    for (int step = 0; step < 8 && 0.7F * fpm != bound; ++step) {
        fpm = std::nextafter(fpm, 0.7F * fpm < bound ? 1.E30F : 0.F);
    }
    return fpm;
}

void check_grid(int msc, int mdc, float flow, float fhigh) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(46, "windp2_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 46;
    m.ocpcomm4.prtest = 46;
    int printed = 0;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::size_t spectrum = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);
    const float sig_low = grid.spcsig.front();
    // Above this, no frequency's lower bound is above 0.7*FPM.
    const float beyond = (m.swcomm3.frinth * grid.spcsig.back()) / 0.7F;
    std::uniform_int_distribution<int> first(1 - mdc / 2, mdc);
    std::uniform_int_distribution<int> count(0, mdc + 2);
    std::uniform_int_distribution<std::size_t> frequency(0, grid.spcsig.size() - 1);

    std::vector<float> port;
    std::vector<float> reference;
    const int samples = 400;
    for (int sample = 0; sample < samples; ++sample) {
        m.swcomm3.iwind = 2;
        m.swcomm3.pwtail(6) = uniform(rng, 0.05F, 0.5F);
        m.swcomm4.testfl = sample % 10 == 3;
        m.ocpcomm4.itest = m.swcomm4.testfl ? 70 : 0;
        differential::store(m);

        // The spectrum at KCGRD(1), among others WINDP2 must not read.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.05F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, m.swcomm3.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        if (sample % 5 == 2) {
            for (float& value : point) {
                const float u = uniform(rng, 0.F, 1.F);
                if (u < 0.1F) {
                    value = 0.F;
                } else if (u < 0.2F) {
                    value = -value;
                }
            }
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        float fpm = 0.F;
        switch (sample % 6) {
            case 0:
                fpm = uniform(rng, 0.F, 1.4F * m.swcomm3.frinth * sig_low);
                break;
            case 1:
                fpm = log_uniform(rng, beyond, 100.F * beyond);
                break;
            case 2:
                fpm = on_bound(m, grid.spcsig[frequency(rng)]);
                break;
            default:
                fpm = log_uniform(rng, sig_low, beyond);
                break;
        }
        const int idwmin = first(rng);
        const int idwmax = idwmin + count(rng) - 1;
        const float sigpkd = fpm;
        const float wind10 = log_uniform(rng, 1.F, 30.F);

        float port_etotw = -1.F;
        float reference_etotw = -1.F;
        windp2(m, io, idwmin, idwmax, sigpkd, fpm, port_etotw, ac2.data(), grid.spcsig.data(),
               wind10);
        windp2_(&idwmin, &idwmax, &sigpkd, &fpm, &reference_etotw, ac2.data(), grid.spcsig.data(),
                &wind10);
        port.push_back(port_etotw);
        reference.push_back(reference_etotw);
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << sample;
        printed += port_text.empty() ? 0 : 1;
    }
    EXPECT_EQ(differential::mismatches<float>(port, reference), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
    EXPECT_GT(printed, 0);
}

TEST(Windp2, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(10, 7, 0.05F, 0.6F);
    check_grid(3, 4, 0.05F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
