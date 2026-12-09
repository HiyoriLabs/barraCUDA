// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// HSOBND against the reference: the check of the significant wave height
// SWAN computes at the boundary points against the one prescribed there,
// compared bit for bit in what it writes to the PRINT unit and in the module
// state. Grids from one point to 30 by 5, so that the table of ITEST 150
// wraps after 13 values, carry JONSWAP-like seas, some without energy, and
// land points, which stand for point 1. The prescribed heights are zero, at
// and just above the threshold of 1E-25, near the computed ones and further
// from them than HSRERR of 0.1 and other values, as in a subdomain with
// offsets MXF and MYF; tracing is on and off.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/physics_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "service/hsobnd.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void hsobnd_(const float* ac2, const float* spcsig, const float* hsibc,
                        const int* kgrpnt);

namespace barracuda::swan {
namespace {

using physics_test::uniform;

constexpr int kUnit = 89;
constexpr int kSamples = 200;

int pick(std::mt19937& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

// The significant wave height of a spectrum as HSOBND computes it, in
// double precision: enough to put the prescribed one near it or not.
double wave_height(const model::Modules& m, const std::vector<float>& spcsig, const float* ac2) {
    const auto& c3 = m.swcomm3;
    double etot = 0.;
    for (int id = 0; id < c3.mdc; ++id) {
        for (int is = 0; is < c3.msc; ++is) {
            const auto sigma = static_cast<double>(spcsig[static_cast<std::size_t>(is)]);
            etot += sigma * sigma * static_cast<double>(ac2[id + c3.mdc * is]);
        }
    }
    return 4. * std::sqrt(etot * static_cast<double>(c3.frintf) * static_cast<double>(c3.ddir));
}

TEST(Hsobnd, MatchesReference) {
    differential::PrintUnit print(kUnit, "hsobnd_test", "matches");
    std::mt19937 rng(4960);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int warned = 0;
    int quiet = 0;
    for (int sample = 0; sample < kSamples; ++sample) {
        model::Modules m{};
        auto& c3 = m.swcomm3;
        auto& o4 = m.ocpcomm4;
        const test::SpectralGrid grid = test::spectral_grid(m, 12, 15, 0.05F, 0.6F);
        const std::array<std::array<int, 2>, 5> sizes = {
            {{1, 1}, {4, 3}, {13, 2}, {14, 1}, {30, 5}}};
        const auto& size = sizes.at(static_cast<std::size_t>(sample % 5));
        c3.mxc = size[0];
        c3.myc = size[1];
        c3.mcgrd = 1 + c3.mxc * c3.myc;
        c3.hsrerr = sample % 3 == 0 ? 0.1F : uniform(rng, 0.F, 0.5F);
        o4.printf = kUnit;
        o4.prtest = kUnit;
        o4.screen = kUnit;
        o4.itest = sample % 4 == 0 ? 150 : pick(rng, 0, 149);
        o4.itrace = sample % 2 == 0 ? 0 : 1000000;
        m.m_parall.mxf = pick(rng, 1, 3);
        m.m_parall.myf = pick(rng, 1, 3);

        // The sea at each point, point 1 included, some points without
        // energy, and some land.
        const auto bins = static_cast<std::size_t>(c3.mdc) * static_cast<std::size_t>(c3.msc);
        std::vector<float> ac2;
        for (int ip = 1; ip <= c3.mcgrd; ++ip) {
            const float hs = uniform(rng, 0.F, 1.F) < 0.1F ? 0.F : uniform(rng, 0.1F, 4.F);
            const std::vector<float> sea =
                test::jonswap(m, grid, std::max(hs, 1.E-3F), uniform(rng, 0.06F, 0.3F),
                              c3.pi2 * uniform(rng, 0.F, 1.F), 4.F, rng);
            if (hs > 0.F) {
                ac2.insert(ac2.end(), sea.begin(), sea.end());
            } else {
                ac2.insert(ac2.end(), bins, 0.F);
            }
        }
        std::vector<int> kgrpnt(static_cast<std::size_t>(c3.mxc * c3.myc));
        for (std::size_t i = 0; i < kgrpnt.size(); ++i) {
            kgrpnt[i] = uniform(rng, 0.F, 1.F) < 0.1F ? 1 : static_cast<int>(i) + 2;
        }

        // The prescribed wave heights at the boundary points.
        std::vector<float> hsibc(static_cast<std::size_t>(c3.mcgrd));
        for (std::size_t ip = 0; ip < hsibc.size(); ++ip) {
            const double hs = wave_height(m, grid.spcsig, &ac2[ip * bins]);
            const int kind = pick(rng, 0, 6);
            if (kind == 0) {
                hsibc[ip] = 0.F;
            } else if (kind == 1) {
                hsibc[ip] = 1.E-25F;
            } else if (kind == 2) {
                hsibc[ip] = std::nextafter(1.E-25F, 1.F);
            } else if (kind == 3) {
                const auto off = static_cast<double>(uniform(rng, -1.F, 1.F));
                hsibc[ip] =
                    static_cast<float>(hs * (1. + (0.5 * static_cast<double>(c3.hsrerr)) * off));
            } else {
                hsibc[ip] = static_cast<float>(hs) * uniform(rng, 0.2F, 3.F) + 0.01F;
            }
        }

        o4.ltrace = o4.itrace > 0;
        differential::store(m);
        hsobnd(m, print.io(), ac2.data(), grid.spcsig.data(), hsibc.data(), kgrpnt.data());
        hsobnd_(ac2.data(), grid.spcsig.data(), hsibc.data(), kgrpnt.data());
        model::Modules after{};
        differential::load(after);

        std::ostringstream where;
        where << "sample " << sample << ": MXC " << c3.mxc << ", MYC " << c3.myc << ", HSRERR "
              << c3.hsrerr << ", ITEST " << o4.itest << ", ITRACE " << o4.itrace;
        const std::vector<std::string> differences = differential::differences(m, after);
        EXPECT_TRUE(differences.empty())
            << (differences.empty() ? "" : differences.front()) << ", " << where.str();
        const auto [port, reference] = print.appended();
        EXPECT_EQ(port, reference) << where.str();
        if (reference.find("WARNING") != std::string::npos) {
            ++warned;
        } else {
            ++quiet;
        }
    }
    // Some samples warn and some do not.
    EXPECT_GT(warned, 100);
    EXPECT_GT(quiet, 10);
}

}  // namespace
}  // namespace barracuda::swan
