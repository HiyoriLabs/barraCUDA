// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CVCHEK against the reference: rotated, slightly irregular curvilinear
// grids in both orientations, with points excluded from the computation so
// that CVLEFT is set by a later triangle or not at all.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "service/cvchek.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void cvchek_(const int* kgrpnt, const float* xcgrid, const float* ycgrid);

namespace barracuda::swan {
namespace {

TEST(Cvchek, MatchesReference) {
    constexpr int mxc = 7;
    constexpr int myc = 5;
    constexpr std::size_t size = std::size_t{mxc} * std::size_t{myc};
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> noise(-0.05F, 0.05F);
    std::uniform_real_distribution<float> angle(0.F, 6.2831853F);

    // Which points are excluded (KGRPNT 1): none, the first corner, a column,
    // or all of them.
    enum class Mask : std::uint8_t { kNone, kCorner, kColumn, kAll };
    for (const Mask mask : {Mask::kNone, Mask::kCorner, Mask::kColumn, Mask::kAll}) {
        for (const bool mirrored : {false, true}) {
            for (const bool cvleft : {false, true}) {
                const float alpha = angle(rng);
                std::vector<float> xcgrid(size);
                std::vector<float> ycgrid(size);
                std::vector<int> kgrpnt(size);
                int next = 2;
                for (int iy = 0; iy < myc; ++iy) {
                    for (int ix = 0; ix < mxc; ++ix) {
                        const std::size_t i = (static_cast<std::size_t>(iy) * std::size_t{mxc}) +
                                              static_cast<std::size_t>(ix);
                        // A gently warped grid with spacings of 100 and 60 m.
                        const float u = (100.F * static_cast<float>(ix)) +
                                        (10.F * math::sin(0.7F * static_cast<float>(iy))) +
                                        (100.F * noise(rng));
                        const float v = (60.F * static_cast<float>(iy)) + (60.F * noise(rng));
                        const float x = (u * math::cos(alpha)) - (v * math::sin(alpha));
                        const float y = (u * math::sin(alpha)) + (v * math::cos(alpha));
                        xcgrid[i] = mirrored ? -x : x;
                        ycgrid[i] = y;
                        const bool excluded = mask == Mask::kAll ||
                                              (mask == Mask::kCorner && ix == 0 && iy == 0) ||
                                              (mask == Mask::kColumn && ix == 0);
                        kgrpnt[i] = excluded ? 1 : next++;
                    }
                }

                model::Modules m{};
                m.swcomm3.mxc = mxc;
                m.swcomm3.myc = myc;
                m.swcomm2.cvleft = cvleft;
                m.swcomm2.xoffs = 1000.F;
                m.swcomm2.yoffs = -500.F;
                differential::store(m);
                fortran::Io io;

                cvchek(m, io, kgrpnt.data(), xcgrid.data(), ycgrid.data());
                cvchek_(kgrpnt.data(), xcgrid.data(), ycgrid.data());

                model::Modules after{};
                differential::load(after);
                const std::vector<std::string> differences = differential::differences(m, after);
                EXPECT_TRUE(differences.empty())
                    << "mask " << static_cast<int>(mask) << " mirrored " << mirrored << " cvleft "
                    << cvleft << ": " << (differences.empty() ? "" : differences[0]);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
