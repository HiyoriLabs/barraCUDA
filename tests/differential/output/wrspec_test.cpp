// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WRSPEC against the reference: spectra all zero and all below 1E-10,
// energy spectra and source terms with negative densities, with the default
// format and number of decimals and with others, written to fort.<nref>.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "output/wrspec.hpp"
#include "spectra.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "writers.hpp"

extern "C" void wrspec_(const int* nref, const float* acloc);

namespace barracuda::swan {
namespace {

enum class Kind : std::uint8_t { kZero, kTiny, kEnergy, kSource, kNaN };

struct Case {
    int mdc;
    int msc;
    Kind kind;
    int dec_spec;
    const char* fix_spec;
    bool trace;
};

TEST(Wrspec, MatchesReference) {
    std::mt19937 rng(5448);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::vector<Case> cases = {
        {36, 24, Kind::kZero, 4, "(200(1X,I4))", false},
        {12, 8, Kind::kTiny, 4, "(200(1X,I4))", true},
        {36, 31, Kind::kEnergy, 4, "(200(1X,I4))", false},
        {24, 20, Kind::kEnergy, 2, "(200(1X,I4))", true},
        {36, 24, Kind::kEnergy, 6, "(200(1X,I8))", false},
        {36, 24, Kind::kEnergy, 4, "(12(1X,I5))", false},
        {18, 12, Kind::kSource, 4, "(200(1X,I4))", false},
        {36, 24, Kind::kSource, 3, "(10(1X,I6))", false},
        {24, 20, Kind::kNaN, 4, "(200(1X,I4))", false},
    };
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        const auto g = testing::spectral_grid(m, c.mdc, c.msc, 0.04F, 1.F, 0.F);
        m.outp_data.dec_spec = c.dec_spec;
        m.outp_data.fix_spec = c.fix_spec;
        m.ocpcomm4.printf = 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
        m.m_parall.iammaster = true;

        std::vector<float> acloc(static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc),
                                 0.F);
        if (c.kind == Kind::kTiny) {
            for (float& value : acloc) {
                value = 1.E-11F * unit(rng);
            }
        } else if (c.kind != Kind::kZero) {
            acloc = testing::jonswap(g, 0.5F + 3.F * unit(rng), 4.F + 10.F * unit(rng),
                                     6.F * unit(rng), rng);
            // A NaN just after the largest density, in WRSPEC's order with IS
            // the inner loop: MAX(EFAC,10.*ABS(ACLOC(ID,IS))) keeps it, and
            // MAX(EFAC,ACLOC(ID,IS)) drops it for the next density, so that
            // the scale comes from the densities after it only.
            if (c.kind == Kind::kNaN) {
                const auto loop_order = [&](std::size_t n) {
                    const auto mdc = static_cast<std::size_t>(c.mdc);
                    const auto msc = static_cast<std::size_t>(c.msc);
                    return ((n % msc) * mdc) + (n / msc);
                };
                std::size_t largest = 0;
                for (std::size_t n = 1; n < acloc.size(); ++n) {
                    if (acloc[loop_order(n)] > acloc[loop_order(largest)]) {
                        largest = n;
                    }
                }
                acloc[loop_order(std::min(largest + 1, acloc.size() - 1))] = differential::kNaN;
            }
            if (c.kind == Kind::kSource) {
                // Source terms take both signs, the negative ones weighing
                // ten times in the scale factor.
                for (float& value : acloc) {
                    value *= unit(rng) < 0.4F ? -0.5F : 2.F;
                }
            }
        }

        const int nref = 31;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                wrspec_(&nref, acloc.data());
                differential::load(after);
            },
            [&](fortran::Io& io) { wrspec(m, io, nref, acloc.data()); },
            [&] { return testing::joined(differential::differences(m, after)); });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_TRUE(written.files.contains("fort.31")) << icase;
        EXPECT_EQ(written.files.contains("fort.32"), c.trace) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
