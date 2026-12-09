// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DEGCNV against the reference, in Cartesian and nautical conventions with
// several north directions, for angles in and out of [0, 360) and at its
// edges.

#include <gtest/gtest.h>

#include <limits>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "service/degcnv.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" float degcnv_(const float* degree);

namespace barracuda::swan {
namespace {

TEST(Degcnv, MatchesReference) {
    std::vector<float> degrees = {0.F,      -0.F,
                                  360.F,    -360.F,
                                  720.F,    180.F,
                                  -180.F,   359.9999F,
                                  -1.E-6F,  1.E-6F,
                                  -1.E-30F, 1.E30F,
                                  -1.E30F,  std::numeric_limits<float>::infinity()};
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> value(-1000.F, 1000.F);
    std::uniform_real_distribution<float> exponent(-3.F, 3.F);
    for (int i = 0; i < 1000; ++i) {
        degrees.push_back(value(rng));
        const float magnitude = math::pow(10.F, exponent(rng));
        degrees.push_back(i % 2 == 0 ? magnitude : -magnitude);
    }

    for (const bool bnaut : {false, true}) {
        for (const float dnorth : {90.F, 0.F, -45.37F, 360.F, 17.3F, 123.456F}) {
            model::Modules m{};
            m.swcomm3.bnaut = bnaut;
            m.swcomm3.dnorth = dnorth;
            differential::store(m);
            fortran::Io io;

            std::vector<float> port;
            std::vector<float> ref;
            for (const float degree : degrees) {
                port.push_back(degcnv(m, io, degree));
                ref.push_back(degcnv_(&degree));
            }
            EXPECT_EQ(differential::mismatches<float>(port, ref), "")
                << "bnaut " << bnaut << " dnorth " << dnorth;

            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty());
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
