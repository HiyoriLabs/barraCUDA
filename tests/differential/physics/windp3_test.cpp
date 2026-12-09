// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WINDP3 against the reference: the limiter of the first- and
// second-generation models, which caps growing bins at their limit and
// raises the others to it. Action densities are above, below and equal to
// the limits, with zeros of both signs and negative values. The directions
// of a sweep may wrap around, be empty or overlap themselves, and some
// sweeps stop short of the highest frequency. One sample in thirty writes
// the test output of TESTFL at ITEST 50.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "physics/windp3.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void windp3_(const int* isstop, const float* alimw, float* ac2, const int* groww,
                        const int* idcmin, const int* idcmax);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// A value of either sign, or a zero of either sign.
float any_value(std::mt19937& rng) {
    const float u = uniform(rng, 0.F, 1.F);
    if (u < 0.05F) {
        return 0.F;
    }
    if (u < 0.1F) {
        return -0.F;
    }
    const float value = log_uniform(rng, 1.E-6F, 10.F);
    return u < 0.2F ? -value : value;
}

void check_grid(int msc, int mdc) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    m.swcomm3.msc = msc;
    m.swcomm3.mdc = mdc;
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(46, "windp3_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 46;
    m.ocpcomm4.prtest = 46;
    int printed = 0;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto nmsc = static_cast<std::size_t>(msc);
    const std::size_t spectrum = static_cast<std::size_t>(mdc) * nmsc;
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);
    std::uniform_int_distribution<int> first(1 - mdc / 2, mdc);
    std::uniform_int_distribution<int> count(0, mdc + 2);
    differential::store(m);

    std::vector<float> port_all;
    std::vector<float> reference_all;
    const int samples = 300;
    for (int sample = 0; sample < samples; ++sample) {
        std::vector<float> alimw(spectrum);
        for (float& value : alimw) {
            value = any_value(rng);
        }
        physics_test::Logicals groww(spectrum);
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = any_value(rng);
        }
        for (std::size_t i = 0; i < spectrum; ++i) {
            groww.set(i, uniform(rng, 0.F, 1.F) < 0.5F);
            if (uniform(rng, 0.F, 1.F) < 0.1F) {
                ac2[spectrum * k1 + i] = alimw[i];
            }
        }

        std::vector<int> idcmin(nmsc);
        std::vector<int> idcmax(nmsc);
        for (std::size_t is = 0; is < nmsc; ++is) {
            idcmin[is] = first(rng);
            idcmax[is] = idcmin[is] + count(rng) - 1;
        }
        const int isstop =
            sample % 5 == 0 ? std::uniform_int_distribution<int>(0, msc - 1)(rng) : msc;

        std::vector<float> reference = ac2;
        m.swcomm4.testfl = sample % 30 == 7;
        m.ocpcomm4.itest = m.swcomm4.testfl ? 50 : 0;
        differential::store(m);
        windp3(m, io, isstop, alimw.data(), ac2.data(), groww.port(), idcmin.data(), idcmax.data());
        windp3_(&isstop, alimw.data(), reference.data(), groww.reference(), idcmin.data(),
                idcmax.data());
        port_all.insert(port_all.end(), ac2.begin(), ac2.end());
        reference_all.insert(reference_all.end(), reference.begin(), reference.end());
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << sample;
        printed += port_text.empty() ? 0 : 1;
    }
    EXPECT_EQ(differential::mismatches<float>(port_all, reference_all), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
    EXPECT_GT(printed, 0);
}

TEST(Windp3, MatchesReference) {
    check_grid(32, 36);
    check_grid(10, 7);
    check_grid(3, 4);
}

}  // namespace
}  // namespace barracuda::swan
