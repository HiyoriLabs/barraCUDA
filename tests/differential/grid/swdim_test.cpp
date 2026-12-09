// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDIM against the reference: curvilinear computational grids at UTM-sized
// coordinates, shifted to their first valid point or to an offset set
// before, and a regular one; with points excluded by exception coordinates
// and by exception depths on a curvilinear or regular bottom grid.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/swdim.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swdim_(int* kgrpnt, const float* depth, float* xcgrid, float* ycgrid);

namespace barracuda::swan {
namespace {

constexpr float kDepthException = -99.F;
constexpr float kXException = -999.F;
constexpr float kYException = -888.F;

struct Case {
    int optg;
    bool lxoffs;
    int igtype;  // of the bottom grid
    int mcgrd;  // on entry
};

TEST(Swdim, MatchesReference) {
    constexpr int mxc = 6;
    constexpr int myc = 5;
    constexpr std::size_t size = std::size_t{mxc} * std::size_t{myc};
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> noise(-0.05F, 0.05F);
    std::uniform_real_distribution<float> depth_value(0.5F, 30.F);
    std::bernoulli_distribution dry(0.15);

    for (const Case c : {Case{3, false, 2, 1}, Case{3, true, 2, 1}, Case{3, true, 1, 4},
                         Case{1, false, 1, 1}, Case{3, false, 2, 7}}) {
        for (const bool exclude_first : {false, true}) {
            const float alpha = c.optg == 1 ? 0.F : 0.6F;
            const float x0 = c.optg == 1 ? 0.F : 451234.F;
            const float y0 = c.optg == 1 ? 0.F : 5812345.F;
            std::vector<float> xcgrid(size);
            std::vector<float> ycgrid(size);
            for (int iy = 0; iy < myc; ++iy) {
                for (int ix = 0; ix < mxc; ++ix) {
                    const std::size_t i = (static_cast<std::size_t>(iy) * std::size_t{mxc}) +
                                          static_cast<std::size_t>(ix);
                    const float u = (100.F * static_cast<float>(ix)) +
                                    (10.F * math::sin(0.7F * static_cast<float>(iy))) +
                                    (100.F * noise(rng));
                    const float v = (60.F * static_cast<float>(iy)) + (60.F * noise(rng));
                    xcgrid[i] = x0 + ((u * math::cos(alpha)) - (v * math::sin(alpha)));
                    ycgrid[i] = y0 + ((u * math::sin(alpha)) + (v * math::cos(alpha)));
                }
            }
            // Points without coordinates: the first one optionally, and an
            // inner one.
            for (const std::size_t i : {std::size_t{0}, std::size_t{mxc + 3}}) {
                if (i != 0 || exclude_first) {
                    xcgrid[i] = kXException;
                    ycgrid[i] = kYException;
                }
            }

            model::Modules m{};
            m.swcomm3.mxc = mxc;
            m.swcomm3.myc = myc;
            m.swcomm3.mcgrd = c.mcgrd;
            m.swcomm2.optg = c.optg;
            m.swcomm2.lxoffs = c.lxoffs;
            m.swcomm2.xoffs = c.lxoffs ? 450000.5F : 0.F;
            m.swcomm2.yoffs = c.lxoffs ? 5812000.25F : 0.F;
            m.swcomm2.excfld(1) = kDepthException;
            m.swcomm2.excfld(8) = kXException;
            m.swcomm2.excfld(9) = kYException;
            m.swcomm2.igtype(1) = c.igtype;
            std::vector<float> depth;
            if (c.igtype == 2) {
                m.swcomm2.mxg(1) = mxc;
                m.swcomm2.myg(1) = myc;
                m.m_parall.mxf = 1;
                m.m_parall.myf = 1;
                depth.resize(size);
            } else {
                // A regular bottom grid around the computational grid, in
                // coordinates relative to the offset.
                constexpr int mxg = 10;
                constexpr int myg = 8;
                m.swcomm2.mxg(1) = mxg;
                m.swcomm2.myg(1) = myg;
                m.swcomm2.xpg(1) = x0 - m.swcomm2.xoffs - 120.F;
                m.swcomm2.ypg(1) = y0 - m.swcomm2.yoffs - 330.F;
                m.swcomm2.dxg(1) = 80.F;
                m.swcomm2.dyg(1) = 90.F;
                m.swcomm2.cospg(1) = 1.F;
                m.swcomm2.sinpg(1) = 0.F;
                depth.resize(std::size_t{mxg} * std::size_t{myg});
            }
            for (float& d : depth) {
                d = dry(rng) ? kDepthException : depth_value(rng);
            }
            differential::store(m);
            fortran::Io io;

            std::vector<int> kgrpnt_port(size, -5);
            std::vector<int> kgrpnt_ref(size, -5);
            std::vector<float> xcgrid_port = xcgrid;
            std::vector<float> xcgrid_ref = xcgrid;
            std::vector<float> ycgrid_port = ycgrid;
            std::vector<float> ycgrid_ref = ycgrid;
            swdim(m, io, kgrpnt_port.data(), depth.data(), xcgrid_port.data(), ycgrid_port.data());
            swdim_(kgrpnt_ref.data(), depth.data(), xcgrid_ref.data(), ycgrid_ref.data());
            const std::string label = "optg " + std::to_string(c.optg) + " lxoffs " +
                                      std::to_string(static_cast<int>(c.lxoffs)) + " igtype " +
                                      std::to_string(c.igtype);
            EXPECT_EQ(differential::mismatches<int>(kgrpnt_port, kgrpnt_ref), "") << label;
            EXPECT_EQ(differential::mismatches<float>(xcgrid_port, xcgrid_ref), "") << label;
            EXPECT_EQ(differential::mismatches<float>(ycgrid_port, ycgrid_ref), "") << label;

            model::Modules after{};
            differential::load(after);
            const std::vector<std::string> differences = differential::differences(m, after);
            EXPECT_TRUE(differences.empty())
                << label << ": " << (differences.empty() ? "" : differences[0]);
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
