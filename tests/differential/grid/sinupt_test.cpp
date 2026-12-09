// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINBTG, SINCMP and SINUPT against the reference: points scattered in and
// around a rotated regular bottom grid and a rotated regular computational
// grid, serial and parallel. SINCMP also on curvilinear grids, at the points
// of the CVMESH test.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "fortran/io.hpp"
#include "grid/curvilinear_grids.hpp"
#include "grid/cvmesh_paths.hpp"
#include "grid/random_grids.hpp"
#include "grid/sinbtg.hpp"
#include "grid/sincmp.hpp"
#include "grid/sinupt.hpp"
#include "mathlib/math.hpp"
#include "support/modules_bridge.hpp"

extern "C" int sinbtg_(const float* xp, const float* yp);
extern "C" int sincmp_(const float* xp, const float* yp, const float* xcgrid, const float* ycgrid,
                       const int* kgrpnt, const int* kgrbnd);
extern "C" void sinupt_(const char* psname, const float* xp, const float* yp, const float* xcgrid,
                        const float* ycgrid, const int* kgrpnt, const int* kgrbnd,
                        std::size_t psname_len);

namespace barracuda::swan {
namespace {

// A regular bottom grid of 1000 m by 1200 m turned by 0.4 rad, and a regular
// computational grid of 600 m by 500 m turned by -0.3 rad, inside it.
void set_grids(model::Modules& m, int igtype) {
    model::Swcomm2& c2 = m.swcomm2;
    c2.optg = 1;
    c2.igtype(1) = igtype;
    c2.mxg(1) = 11;
    c2.myg(1) = 31;
    c2.dxg(1) = 100.F;
    c2.dyg(1) = 40.F;
    c2.xpg(1) = 500.F;
    c2.ypg(1) = -200.F;
    c2.cospg(1) = math::cos(0.4F);
    c2.sinpg(1) = math::sin(0.4F);
    c2.xoffs = 1000.F;
    c2.yoffs = 2000.F;
    model::Swcomm3& c3 = m.swcomm3;
    c3.xpc = 300.F;
    c3.ypc = 500.F;
    c3.cospc = math::cos(-0.3F);
    c3.sinpc = math::sin(-0.3F);
    c3.xclen = 600.F;
    c3.yclen = 500.F;
    c3.mxc = 13;
    c3.myc = 11;
    c3.xcgmin = 300.F;
    c3.xcgmax = 1000.F;
    c3.ycgmin = 300.F;
    c3.ycgmax = 1100.F;
}

std::vector<std::string> unchanged(const model::Modules& m) {
    model::Modules after{};
    differential::load(after);
    return differential::differences(m, after);
}

TEST(Sinbtg, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> x(-200.F, 1500.F);
    std::uniform_real_distribution<float> y(-400.F, 1500.F);
    int inside = 0;
    int outside = 0;
    for (const int igtype : {1, 2}) {
        model::Modules m{};
        set_grids(m, igtype);
        differential::store(m);
        fortran::Io io;
        for (int point = 0; point < 2000; ++point) {
            const float xp = x(rng);
            const float yp = y(rng);
            const bool port = sinbtg(m, io, xp, yp);
            EXPECT_EQ(static_cast<int>(port), sinbtg_(&xp, &yp))
                << "igtype " << igtype << " at " << xp << ", " << yp;
            ++(port ? inside : outside);
        }
        const std::vector<std::string> differences = unchanged(m);
        EXPECT_TRUE(differences.empty()) << differences[0];
    }
    EXPECT_GT(inside, 0);
    EXPECT_GT(outside, 0);
}

TEST(Sincmp, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> x(200.F, 1200.F);
    std::uniform_real_distribution<float> y(0.F, 1200.F);
    constexpr std::size_t mcgrd = std::size_t{13} * 11;
    const std::vector<float> xcgrid(mcgrd, 0.F);
    const std::vector<float> ycgrid(mcgrd, 0.F);
    const std::vector<int> kgrpnt(mcgrd, 1);
    const std::vector<int> kgrbnd(4, 0);
    for (const bool parll : {false, true}) {
        int inside = 0;
        int outside = 0;
        model::Modules m{};
        set_grids(m, 1);
        m.m_parall.parll = parll;
        differential::store(m);
        fortran::Io io;
        for (int point = 0; point < 2000; ++point) {
            const float xp = x(rng);
            const float yp = y(rng);
            const bool port =
                sincmp(m, io, xp, yp, xcgrid.data(), ycgrid.data(), kgrpnt.data(), kgrbnd.data());
            EXPECT_EQ(static_cast<int>(port),
                      sincmp_(&xp, &yp, xcgrid.data(), ycgrid.data(), kgrpnt.data(), kgrbnd.data()))
                << "parll " << parll << " at " << xp << ", " << yp;
            ++(port ? inside : outside);
        }
        const std::vector<std::string> differences = unchanged(m);
        EXPECT_TRUE(differences.empty()) << differences[0];
        EXPECT_GT(inside, 0);
        EXPECT_GT(outside, 0);
    }
}

TEST(Sincmp, CurvilinearGrids) {
    // CVMESH tells whether a point lies in the grid. In parallel, one that
    // it cannot place still counts when it lies in the box XCGMIN..XCGMAX,
    // YCGMIN..YCGMAX, here shifted from the grid so that some points that
    // CVMESH places lie outside it and some outside the grid lie in it.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const differential::CurvilinearGrid curved = differential::curved_grid(9, 7);
    differential::CurvilinearGrid islands = differential::curved_grid(10, 8);
    differential::set_mask(islands, differential::islands_and_holes());
    differential::CurvilinearGrid polar = differential::polar_grid(4, 12, 0.5);
    differential::set_mask(polar, differential::random_kgrpnt(rng, 4, 12, 0.85));
    ASSERT_GT(polar.ngrbnd, 0);
    for (const bool parll : {false, true}) {
        int inside = 0;
        int outside = 0;
        int boxed = 0;
        int skipped = 0;
        for (const differential::CurvilinearGrid* g :
             std::array<const differential::CurvilinearGrid*, 3>{&curved, &islands, &polar}) {
            model::Modules m{};
            m.swcomm2.optg = 3;
            differential::set_grid(m, *g);
            m.m_parall.parll = parll;
            const auto [xmin, xmax] = std::minmax_element(g->xcgrid.begin(), g->xcgrid.end());
            const auto [ymin, ymax] = std::minmax_element(g->ycgrid.begin(), g->ycgrid.end());
            model::Swcomm3& c3 = m.swcomm3;
            c3.xcgmin = *xmin + (0.25F * (*xmax - *xmin));
            c3.xcgmax = *xmax + (0.25F * (*xmax - *xmin));
            c3.ycgmin = *ymin - (0.25F * (*ymax - *ymin));
            c3.ycgmax = *ymax - (0.25F * (*ymax - *ymin));
            differential::store(m);
            fortran::Io io;
            const differential::CvmeshLocator locator(*g, g->kgrbnd, g->ngrbnd, false);
            const std::string what = "parll " + std::to_string(static_cast<int>(parll)) + ", mxc " +
                                     std::to_string(g->mxc);
            differential::visit_points(
                *g, locator, rng, what, [&](float xp, float yp, const std::string& where) {
                    bool before = false;
                    if (locator.locate(xp, yp, before) == differential::CvmeshPath::kSkipped) {
                        ++skipped;
                        return;
                    }
                    const bool port = sincmp(m, io, xp, yp, locator.x(), locator.y(),
                                             g->kgrpnt.data(), locator.kgrbnd());
                    EXPECT_EQ(static_cast<int>(port), sincmp_(&xp, &yp, locator.x(), locator.y(),
                                                              g->kgrpnt.data(), locator.kgrbnd()))
                        << where << " at " << xp << ", " << yp;
                    float xc = 0.F;
                    float yc = 0.F;
                    cvmesh_(&xp, &yp, &xc, &yc, g->kgrpnt.data(), locator.x(), locator.y(),
                            locator.kgrbnd());
                    if (xc != -99.F) {
                        ++inside;
                    } else {
                        ++(port ? boxed : outside);
                    }
                });
            const std::vector<std::string> differences = unchanged(m);
            EXPECT_TRUE(differences.empty()) << differences[0];
        }
        EXPECT_GT(inside, 4000);
        EXPECT_GT(outside, 600);
        if (parll) {
            EXPECT_GT(boxed, 400);
        } else {
            EXPECT_EQ(boxed, 0);
        }
        EXPECT_LT(skipped, 500);
    }
}

TEST(Sinupt, PointsInBothGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> along(0.F, 1.F);
    constexpr std::size_t mcgrd = std::size_t{13} * 11;
    const std::vector<float> xcgrid(mcgrd, 0.F);
    const std::vector<float> ycgrid(mcgrd, 0.F);
    const std::vector<int> kgrpnt(mcgrd, 1);
    const std::vector<int> kgrbnd(4, 0);
    constexpr std::string_view psname = "BUOYS";
    for (const int igtype : {1, 2}) {
        model::Modules m{};
        set_grids(m, igtype);
        differential::store(m);
        fortran::Io io;
        const model::Swcomm3& c3 = m.swcomm3;
        for (int point = 0; point < 200; ++point) {
            const float xc = along(rng) * c3.xclen;
            const float yc = along(rng) * c3.yclen;
            const float xp = c3.xpc + ((xc * c3.cospc) - (yc * c3.sinpc));
            const float yp = c3.ypc + ((xc * c3.sinpc) + (yc * c3.cospc));
            sinupt(m, io, psname, xp, yp, xcgrid.data(), ycgrid.data(), kgrpnt.data(),
                   kgrbnd.data());
            sinupt_(psname.data(), &xp, &yp, xcgrid.data(), ycgrid.data(), kgrpnt.data(),
                    kgrbnd.data(), psname.size());
        }
        const std::vector<std::string> differences = unchanged(m);
        EXPECT_TRUE(differences.empty()) << differences[0];
    }
}

}  // namespace
}  // namespace barracuda::swan
