// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CGINIT against the reference: regular and curvilinear grids, 2-D and 1-D,
// dried by exception depths on an aligned bottom grid or fully wet on an
// interpolated one, with the module arrays CGINIT allocates either
// unallocated or allocated beforehand with other shapes and values. Each
// case also runs after a severe error, which stops CGINIT once it has
// decomposed the domain.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "grid/cgboun.hpp"
#include "grid/cginit.hpp"
#include "grid/random_grids.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void cginit_(int* logcom);

namespace barracuda::swan {
namespace {

using fortran::Bounds;

constexpr float kDepthException = -99.F;
constexpr float kXException = -999.F;
constexpr float kYException = -888.F;

enum class Bottom : std::uint8_t {
    aligned,  // regular, with its nodes on the grid points and the mask's dry points
    interpolated,  // regular, finer and rotated, fully wet
    curvilinear,  // on the computational grid, with the mask's dry points
};

struct Case {
    int optg;
    int mxc;
    int myc;
    Bottom bottom;
    bool preallocated;
    bool severe;  // LEVERR 4, so that STPNOW is true
};

std::string describe(const Case& c) {
    return "optg " + std::to_string(c.optg) + " " + std::to_string(c.mxc) + "x" +
           std::to_string(c.myc) + " bottom " + std::to_string(static_cast<int>(c.bottom)) +
           " preallocated " + std::to_string(static_cast<int>(c.preallocated)) + " severe " +
           std::to_string(static_cast<int>(c.severe));
}

// The modules as SWREAD leaves them before CGINIT, for a grid whose wet points
// are those of mask (Fortran order, wet where > 1).
model::Modules setup(const Case& c, const std::vector<int>& mask, std::mt19937& rng) {
    const int mxc = c.mxc;
    const int myc = c.myc;
    const std::size_t size = static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc);
    std::uniform_real_distribution<float> noise(-0.05F, 0.05F);
    std::uniform_real_distribution<float> depth_value(0.5F, 30.F);
    std::bernoulli_distribution coordinates_missing(0.5);

    model::Modules m{};
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& g = m.m_genarr;
    c2.optg = c.optg;
    c3.mxc = mxc;
    c3.myc = myc;
    c3.mcgrd = 1;
    c3.oned = myc == 1;
    c3.mdc = 6;
    c3.msc = 4;
    c2.excfld(1) = kDepthException;
    c2.excfld(8) = kXException;
    c2.excfld(9) = kYException;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    m.ocpcomm4.maxerr = 1;
    m.ocpcomm4.leverr = c.severe ? 4 : 0;

    constexpr float xpc = 1250.F;
    constexpr float ypc = -730.F;
    constexpr float dx = 50.F;
    constexpr float dy = 40.F;
    const float alpc = c.bottom == Bottom::interpolated ? 0.3F : 0.F;
    g.xcgrid.allocate({mxc, myc});
    g.ycgrid.allocate({mxc, myc});
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const auto fx = static_cast<float>(ix - 1);
            const auto fy = static_cast<float>(iy - 1);
            if (c.optg == 1) {
                g.xcgrid(ix, iy) =
                    xpc + ((fx * dx * math::cos(alpc)) - (fy * dy * math::sin(alpc)));
                g.ycgrid(ix, iy) =
                    ypc + ((fx * dx * math::sin(alpc)) + (fy * dy * math::cos(alpc)));
            } else {
                constexpr float alpha = 0.6F;
                const float u = (100.F * fx) + (10.F * math::sin(0.7F * fy)) + (100.F * noise(rng));
                const float v = (60.F * fy) + (60.F * noise(rng));
                g.xcgrid(ix, iy) = 451234.F + ((u * math::cos(alpha)) - (v * math::sin(alpha)));
                g.ycgrid(ix, iy) = 5812345.F + ((u * math::sin(alpha)) + (v * math::cos(alpha)));
            }
        }
    }

    if (c.bottom == Bottom::interpolated) {
        constexpr int mxg = 14;
        constexpr int myg = 12;
        c2.igtype(1) = 1;
        c2.mxg(1) = mxg;
        c2.myg(1) = myg;
        c2.xpg(1) = xpc - 75.F;
        c2.ypg(1) = ypc - 60.F;
        c2.dxg(1) = 33.F;
        c2.dyg(1) = 29.F;
        c2.cospg(1) = math::cos(0.1F);
        c2.sinpg(1) = math::sin(0.1F);
        g.depth.allocate({static_cast<fortran::Index>(mxg * myg)});
        for (int i = 1; i <= mxg * myg; ++i) {
            g.depth(i) = depth_value(rng);
        }
    } else {
        c2.igtype(1) = c.bottom == Bottom::aligned ? 1 : 2;
        c2.mxg(1) = mxc;
        c2.myg(1) = myc;
        c2.xpg(1) = xpc;
        c2.ypg(1) = ypc;
        c2.dxg(1) = dx;
        c2.dyg(1) = dy;
        c2.cospg(1) = 1.F;
        c2.sinpg(1) = 0.F;
        g.depth.allocate({static_cast<int>(size)});
        for (std::size_t i = 0; i < size; ++i) {
            g.depth.data()[i] = mask[i] > 1 ? depth_value(rng) : kDepthException;
            // A curvilinear grid point may be dry for want of coordinates
            // instead.
            if (mask[i] <= 1 && c.bottom == Bottom::curvilinear && coordinates_missing(rng)) {
                g.xcgrid.data()[i] = kXException;
                g.ycgrid.data()[i] = kYException;
            }
        }
    }

    if (c.preallocated) {
        model::MParall& p = m.m_parall;
        p.kgrpgl.allocate({mxc, myc}, -7);
        p.kgrbgl.allocate({(4 * static_cast<int>(size)) + 8}, -3);
        p.iblkad.allocate({5}, 2);
        p.xgrdgl.allocate({Bounds(0, 2), Bounds(1, 2)}, 3.5F);
        p.ygrdgl.allocate({mxc, myc}, -1.F);
        g.kgrpnt.allocate({mxc, myc}, 9);
        g.kgrbnd.allocate({3}, 4);
        g.ac2.allocate({2, 3, 2}, 7.F);
        m.swangriddata.xcugrd.allocate({2}, 1.5F);
        m.swangriddata.ycugrd.allocate({Bounds(0, 0)}, -2.5F);
        m.swangriddata.vmark.allocate({1}, 3);
    }
    return m;
}

// Whether the outlines of mask fit in the MCGRD points CGINIT makes room for,
// as they do on realistic grids but not on every small random mask.
bool outline_fits(const std::vector<int>& mask, int mxc, int myc, int mcgrd) {
    model::Modules m{};
    m.swcomm3.mxc = mxc;
    m.swcomm3.myc = myc;
    m.swcomm3.mcgrd = mcgrd;
    fortran::Io io;
    std::vector<int> kgrpnt = mask;
    std::vector<int> kgrbnd((8 * mask.size()) + 16);
    cgboun(m, io, kgrpnt.data(), kgrbnd.data());
    return m.swcomm3.ngrbnd <= mcgrd;
}

void compare(const Case& c, const std::vector<int>& mask, std::mt19937& rng) {
    model::Modules m = setup(c, mask, rng);
    differential::store(m);
    fortran::Io io;

    std::bernoulli_distribution coin(0.5);
    std::array<bool, 7> logcom_port{};
    std::array<int, 7> logcom_ref{};
    for (std::size_t i = 0; i < logcom_port.size(); ++i) {
        logcom_port[i] = coin(rng);
        logcom_ref[i] = logcom_port[i] ? 1 : 0;
    }
    cginit(m, io, logcom_port.data());
    cginit_(logcom_ref.data());
    for (std::size_t i = 0; i < logcom_port.size(); ++i) {
        EXPECT_EQ(logcom_port[i] ? 1 : 0, logcom_ref[i]) << describe(c) << " LOGCOM " << i + 1;
    }

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << describe(c) << ": " << (differences.empty() ? "" : differences[0]);
}

TEST(Cginit, TwoDimensionalGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const bool severe : {false, true}) {
        for (const int optg : {1, 3}) {
            for (const bool preallocated : {false, true}) {
                for (const double wet : {0.85, 1.0}) {
                    constexpr int mxc = 10;
                    constexpr int myc = 8;
                    std::vector<int> mask;
                    bool fits = false;
                    for (int attempt = 0; attempt < 100 && !fits; ++attempt) {
                        mask = differential::random_kgrpnt(rng, mxc, myc, wet);
                        fits =
                            outline_fits(mask, mxc, myc, differential::stabilise(mask, mxc, myc));
                    }
                    ASSERT_TRUE(fits);
                    const Bottom bottom = optg == 1 ? Bottom::aligned : Bottom::curvilinear;
                    compare({optg, mxc, myc, bottom, preallocated, severe}, mask, rng);
                }
            }
        }
        for (const bool preallocated : {false, true}) {
            const std::vector<int> all_wet(std::size_t{6} * std::size_t{4}, 2);
            compare({1, 6, 4, Bottom::interpolated, preallocated, severe}, all_wet, rng);
        }
    }
}

TEST(Cginit, OneDimensionalGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const bool severe : {false, true}) {
        for (const bool preallocated : {false, true}) {
            for (const double wet : {0.5, 1.0}) {
                constexpr int mxc = 9;
                // On a 1-D bottom grid SVALQI dries a point whose right
                // neighbour is dry, so two neighbours keep one point wet.
                std::vector<int> mask = differential::random_kgrpnt(rng, mxc, 1, wet);
                mask[std::size_t{mxc / 2}] = 2;
                mask[std::size_t{(mxc / 2) + 1}] = 2;
                compare({1, mxc, 1, Bottom::aligned, preallocated, severe}, mask, rng);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
