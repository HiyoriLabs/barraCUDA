// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSFILL against the reference: frequency ranges of a few to many bins, and
// full circles and sectors of directions on regular and curvilinear grids,
// including directions along the lines of a regular grid, which SSFILL turns
// a little.

#include <gtest/gtest.h>

#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/ssfill.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void ssfill_(float* spcsig, float* spcdir);

namespace barracuda::swan {
namespace {

struct Directions {
    float spdir1;
    float ddir;
    int mdc;
};

TEST(Ssfill, MatchesReference) {
    constexpr float pi = std::numbers::pi_v<float>;
    const std::vector<Directions> sets = {
        {0.F, (2.F * pi) / 36.F, 36},  // a full circle, along the grid lines
        {0.3F, (2.F * pi) / 24.F, 24},  // a full circle along a rotated grid
        {-0.25F * pi, (0.5F * pi) / 9.F, 10},  // a sector from -45 to 45 degrees
        {0.1234F, 0.0873F, 17},  // nowhere near a grid line
    };
    int turned = 0;
    for (const int optg : {1, 3}) {
        for (const float alpc : {0.F, 0.3F}) {
            for (const Directions& d : sets) {
                for (const int msc : {3, 24, 37}) {
                    for (const bool preallocated : {false, true}) {
                        model::Modules m{};
                        m.swcomm2.optg = optg;
                        model::Swcomm3& c3 = m.swcomm3;
                        c3.pi = pi;
                        c3.alpc = alpc;
                        c3.spdir1 = d.spdir1;
                        c3.ddir = d.ddir;
                        c3.mdc = d.mdc;
                        c3.msc = msc;
                        c3.slow = 2.F * pi * 0.04F;
                        c3.shig = 2.F * pi * 1.F;
                        c3.frintf = -1.F;
                        c3.frinth = -1.F;
                        if (preallocated) {
                            m.m_wcap.sigpow.allocate({msc, 6}, 5.F);
                        }
                        differential::store(m);
                        fortran::Io io;

                        const std::size_t ndir = static_cast<std::size_t>(d.mdc) * 6;
                        std::vector<float> spcsig_port(static_cast<std::size_t>(msc), -1.F);
                        std::vector<float> spcsig_ref = spcsig_port;
                        std::vector<float> spcdir_port(ndir, -1.F);
                        std::vector<float> spcdir_ref = spcdir_port;
                        ssfill(m, io, spcsig_port.data(), spcdir_port.data());
                        ssfill_(spcsig_ref.data(), spcdir_ref.data());
                        const std::string label =
                            "optg " + std::to_string(optg) + " alpc " + std::to_string(alpc) +
                            " spdir1 " + std::to_string(d.spdir1) + " msc " + std::to_string(msc);
                        EXPECT_EQ(differential::mismatches<float>(spcsig_port, spcsig_ref), "")
                            << label;
                        EXPECT_EQ(differential::mismatches<float>(spcdir_port, spcdir_ref), "")
                            << label;
                        for (int id = 1; id <= d.mdc; ++id) {
                            if (spcdir_port[static_cast<std::size_t>(id - 1)] !=
                                d.spdir1 + (static_cast<float>(id - 1) * d.ddir)) {
                                ++turned;
                            }
                        }

                        model::Modules after{};
                        differential::load(after);
                        const std::vector<std::string> differences =
                            differential::differences(m, after);
                        EXPECT_TRUE(differences.empty())
                            << label << ": " << (differences.empty() ? "" : differences[0]);
                    }
                }
            }
        }
    }
    // Directions along grid lines were turned.
    EXPECT_GT(turned, 0);
}

}  // namespace
}  // namespace barracuda::swan
