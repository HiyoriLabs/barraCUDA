// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXC against the reference: frames, 'H' frames in grid coordinates,
// curves, point lists, nested and unstructured sets, and an unknown type,
// on rotated regular grids, one- and two-dimensional, repeating or not,
// with land points, in a parallel run's subdomain, and on grids SWOEXC
// does not transform; and all but 'H' frames on curvilinear grids, where
// CVMESH places each point in the global grid.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/curvilinear_grids.hpp"
#include "grid/cvmesh_paths.hpp"
#include "grid/random_grids.hpp"
#include "output/swoexc.hpp"
#include "quantities.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swoexc_(const char* pstype, const int* opi, const float* opr, const float* x,
                        const float* y, const int* mip, float* xp, float* yp, float* xc, float* yc,
                        const int* kgrpnt, const float* xcgrid, const float* ycgrid,
                        const int* cross, std::size_t pstype_len);

namespace barracuda::swan {
namespace {

constexpr float kPi = 3.14159265F;

// True if some point of an 'H' frame, xmin + i*dx (i < n) shifted by the
// subdomain's offset, lands just below the grid's first line, where SWAN's
// EVALF reads outside XCGRID.
bool below_first_line(float xmin, float dx, int n, int offset) {
    for (int i = 0; i < n; ++i) {
        const double v = static_cast<double>(xmin) + i * static_cast<double>(dx) - offset + 1;
        if (v >= -0.0105 && v < 1.E-4) {
            return true;
        }
    }
    return false;
}

TEST(Swoexc, MatchesReference) {
    std::mt19937 rng(1148);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    const std::array pstypes{'F', 'H', 'C', 'P', 'N', 'U', 'X'};
    model::Modules m{};
    testing::set_quantities(m);

    for (int icase = 0; icase < 3000; ++icase) {
        const char pstype = pstypes[static_cast<std::size_t>(icase) % pstypes.size()];
        auto& g = m.swcomm3;
        g.mxc = pick(2, 7);
        g.oned = pstype != 'H' && pick(0, 5) == 0;
        g.myc = g.oned ? 1 : pick(2, 5);
        m.swcomm2.optg = std::array{1, 1, 1, 1, 1, 1, 5, 2}[static_cast<std::size_t>(pick(0, 7))];
        m.swcomm4.kreptx = pick(0, 3) == 0 ? 1 : 0;
        m.m_parall.mxf = pick(0, 3) == 0 ? pick(2, 4) : 1;
        m.m_parall.myf = pick(0, 3) == 0 ? pick(2, 4) : 1;

        // A rotated regular grid, as SWAN sets it up.
        const float xpc = 2.E5F * unit(rng) - 1.E5F;
        const float ypc = 2.E5F * unit(rng) - 1.E5F;
        const float alpc = pick(0, 2) == 0 ? 0.F : 2.F * kPi * unit(rng);
        g.dx = 10.F + 5000.F * unit(rng);
        g.dy = 10.F + 5000.F * unit(rng);
        g.cospc = std::cos(alpc);
        g.sinpc = std::sin(alpc);
        g.xcp = -xpc * g.cospc - ypc * g.sinpc;
        g.ycp = xpc * g.sinpc - ypc * g.cospc;
        const auto user_x = [&](float i, float j) {
            return xpc + i * g.dx * g.cospc - j * g.dy * g.sinpc;
        };
        const auto user_y = [&](float i, float j) {
            return ypc + i * g.dx * g.sinpc + j * g.dy * g.cospc;
        };
        const auto cells = static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(g.myc);
        std::vector<int> kgrpnt(cells);
        std::vector<float> xcgrid(cells);
        std::vector<float> ycgrid(cells);
        int next = 2;
        for (int j = 0; j < g.myc; ++j) {
            for (int i = 0; i < g.mxc; ++i) {
                const auto k = static_cast<std::size_t>(i) +
                               static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(j);
                kgrpnt[k] = unit(rng) < 0.2F ? 1 : next++;
                xcgrid[k] = user_x(static_cast<float>(i), static_cast<float>(j)) + unit(rng);
                ycgrid[k] = user_y(static_cast<float>(i), static_cast<float>(j)) + unit(rng);
            }
        }
        g.mcgrd = next - 1;

        // The point set: opi/opr for frames, x/y for the others.
        std::array<int, 2> opi{pick(1, 8), pick(1, 8)};
        std::array<float, 5> opr{};
        int mip = opi[0] * opi[1];
        if (pstype == 'F') {
            const float i0 = static_cast<float>(g.mxc) * (1.4F * unit(rng) - 0.2F);
            const float j0 = static_cast<float>(g.myc) * (1.4F * unit(rng) - 0.2F);
            opr = {user_x(i0, j0), user_y(i0, j0), g.dx * static_cast<float>(g.mxc) * unit(rng),
                   g.dy * static_cast<float>(g.myc) * unit(rng), 2.F * kPi * unit(rng)};
        } else if (pstype == 'H') {
            const int mxf = m.m_parall.mxf;
            const int myf = m.m_parall.myf;
            float xmin = 0.F;
            float ymin = 0.F;
            float dcx = 0.F;
            float dcy = 0.F;
            if (icase % 4 == 1) {
                // A single point at the grid's far edges, inside or just
                // outside the 0.01 margin, or just outside the first line.
                opi = {1, 1};
                mip = 1;
                const std::array xs{-0.0101F, 0.F, static_cast<float>(g.mxc - 1),
                                    static_cast<float>(g.mxc - 1) + 0.0099F,
                                    static_cast<float>(g.mxc - 1) + 0.0101F};
                const std::array ys{-0.0101F, 0.F, static_cast<float>(g.myc - 1),
                                    static_cast<float>(g.myc - 1) + 0.0099F,
                                    static_cast<float>(g.myc - 1) + 0.0101F};
                xmin = xs[static_cast<std::size_t>(pick(0, static_cast<int>(xs.size()) - 1))] +
                       static_cast<float>(mxf - 1);
                ymin = ys[static_cast<std::size_t>(pick(0, static_cast<int>(ys.size()) - 1))] +
                       static_cast<float>(myf - 1);
            } else {
                do {
                    xmin = static_cast<float>(g.mxc + 1) * unit(rng) - 1.5F +
                           static_cast<float>(mxf - 1);
                    dcx = 0.2F + 1.1F * unit(rng);
                } while (below_first_line(xmin, dcx, opi[0], mxf));
                do {
                    ymin = static_cast<float>(g.myc + 1) * unit(rng) - 1.5F +
                           static_cast<float>(myf - 1);
                    dcy = 0.2F + 1.1F * unit(rng);
                } while (below_first_line(ymin, dcy, opi[1], myf));
            }
            opr = {xmin + static_cast<float>(opi[0] - 1) * dcx,
                   ymin + static_cast<float>(opi[1] - 1) * dcy, xmin, ymin, 2.F * kPi * unit(rng)};
        } else {
            mip = pick(1, 12);
        }
        const auto n = static_cast<std::size_t>(mip);
        std::vector<float> x(n);
        std::vector<float> y(n);
        for (std::size_t ip = 0; ip < n; ++ip) {
            const float i = static_cast<float>(g.mxc) * (1.4F * unit(rng) - 0.2F);
            const float j = static_cast<float>(g.myc) * (1.4F * unit(rng) - 0.2F);
            x[ip] = user_x(i, j);
            y[ip] = user_y(i, j);
        }
        // Leftovers of an earlier output request, kept where SWOEXC sets nothing.
        auto& c1 = m.swcomm1;
        for (float* v : {&c1.alpq, &c1.cospq, &c1.sinpq, &c1.xpq, &c1.ypq, &c1.xqlen, &c1.yqlen,
                         &c1.xqp, &c1.yqp, &m.ocpcomm3.dxq, &m.ocpcomm3.dyq}) {
            *v = unit(rng);
        }
        m.ocpcomm3.mxq = pick(0, 9);
        m.ocpcomm3.myq = pick(0, 9);
        std::vector<float> xp(n);
        std::vector<float> yp(n);
        std::vector<float> xc(n);
        std::vector<float> yc(n);
        for (auto* v : {&xp, &yp, &xc, &yc}) {
            for (float& value : *v) {
                value = 1.E4F * unit(rng);
            }
        }
        auto xp_ref = xp;
        auto yp_ref = yp;
        auto xc_ref = xc;
        auto yc_ref = yc;
        const auto cross = std::make_unique<bool[]>(4 * n);
        const std::vector<int> cross_ref(4 * n, 0);
        differential::store(m);
        fortran::Io io;

        swoexc(m, io, pstype, opi.data(), opr.data(), x.data(), y.data(), mip, xp.data(), yp.data(),
               xc.data(), yc.data(), kgrpnt.data(), xcgrid.data(), ycgrid.data(), cross.get());
        swoexc_(&pstype, opi.data(), opr.data(), x.data(), y.data(), &mip, xp_ref.data(),
                yp_ref.data(), xc_ref.data(), yc_ref.data(), kgrpnt.data(), xcgrid.data(),
                ycgrid.data(), cross_ref.data(), 1);

        EXPECT_EQ(differential::mismatches<float>(xp, xp_ref), "") << icase;
        EXPECT_EQ(differential::mismatches<float>(yp, yp_ref), "") << icase;
        EXPECT_EQ(differential::mismatches<float>(xc, xc_ref), "") << icase;
        EXPECT_EQ(differential::mismatches<float>(yc, yc_ref), "") << icase;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << icase;
    }
}

// A set of output locations: its type, OPI and OPR for a frame, X and Y for
// the others, and XP and YP on entry, which SWOEXC transforms as they are
// for an unknown type.
struct PointSet {
    char pstype = ' ';
    std::array<int, 2> opi{1, 1};
    std::array<float, 5> opr{};
    int mip = 0;
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> xp;
    std::vector<float> yp;
};

// count sets of output locations around the curvilinear grid g, of each
// type but 'H' in turn. Their points are the CVMESH test's, and frames
// whose points are all such points. Points on which CVMESH would print a
// message are left out, as cvmesh_paths.hpp tells, and so are the points
// for which NEWTON would read before the grid: SWOEXC passes it the global
// grid in module arrays, before which the values are undefined.
std::vector<PointSet> point_sets(const differential::CurvilinearGrid& g, std::mt19937& rng,
                                 int count) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    model::Modules global{};
    differential::set_grid(global, g);
    differential::store(global);
    const differential::CvmeshLocator locator(g, g.kgrbnd, g.ngrbnd, false);
    const auto clean = [&locator](float xp, float yp) {
        bool before = false;
        return locator.locate(xp, yp, before) != differential::CvmeshPath::kSkipped && !before;
    };
    std::vector<std::pair<float, float>> pool;
    differential::visit_points(g, locator, rng, "",
                               [&](float xp, float yp, const std::string& /*where*/) {
                                   if (clean(xp, yp)) {
                                       pool.emplace_back(xp, yp);
                                   }
                               });
    std::uniform_int_distribution<std::size_t> any(0, pool.size() - 1);
    const auto [xmin, xmax] = std::minmax_element(g.xcgrid.begin(), g.xcgrid.end());
    const auto [ymin, ymax] = std::minmax_element(g.ycgrid.begin(), g.ycgrid.end());

    const std::array pstypes{'F', 'C', 'P', 'N', 'U', 'X'};
    std::vector<PointSet> sets;
    for (int n = 0; n < count; ++n) {
        PointSet s;
        s.pstype = pstypes[static_cast<std::size_t>(n) % pstypes.size()];
        if (s.pstype == 'F') {
            // A frame from a point of the pool, drawn again until each of
            // its points is clean. SWOEXC places the frame's points without
            // transforming them when OPTG is 2.
            bool all_clean = false;
            for (int attempt = 0; attempt < 100 && !all_clean; ++attempt) {
                s.opi = {pick(1, 4), pick(1, 4)};
                const auto [x0, y0] = pool[any(rng)];
                s.opr = {x0, y0, 0.4F * (*xmax - *xmin) * unit(rng),
                         0.4F * (*ymax - *ymin) * unit(rng), 2.F * kPi * unit(rng)};
                s.mip = s.opi[0] * s.opi[1];
                const auto n_points = static_cast<std::size_t>(s.mip);
                s.x.assign(n_points, 0.F);
                s.y.assign(n_points, 0.F);
                s.xp.assign(n_points, 0.F);
                s.yp.assign(n_points, 0.F);
                std::vector<float> xc(n_points);
                std::vector<float> yc(n_points);
                model::Modules frame{};
                frame.swcomm2.optg = 2;
                frame.swcomm3.mxc = g.mxc;
                frame.swcomm3.myc = g.myc;
                fortran::Io io;
                swoexc(frame, io, 'F', s.opi.data(), s.opr.data(), s.x.data(), s.y.data(), s.mip,
                       s.xp.data(), s.yp.data(), xc.data(), yc.data(), g.kgrpnt.data(),
                       g.xcgrid.data(), g.ycgrid.data(), nullptr);
                all_clean = true;
                for (std::size_t ip = 0; ip < n_points; ++ip) {
                    all_clean = all_clean && clean(s.xp[ip], s.yp[ip]);
                }
            }
            if (!all_clean) {
                continue;
            }
        } else {
            s.mip = pick(1, 12);
            for (int ip = 0; ip < s.mip; ++ip) {
                const auto [x, y] = pool[any(rng)];
                s.x.push_back(x);
                s.y.push_back(y);
                const auto [xp, yp] = pool[any(rng)];
                s.xp.push_back(s.pstype == 'X' ? xp : 1.E4F * unit(rng));
                s.yp.push_back(s.pstype == 'X' ? yp : 1.E4F * unit(rng));
            }
        }
        sets.push_back(s);
    }
    return sets;
}

TEST(Swoexc, CurvilinearGrids) {
    // The global grid is in M_PARALL, and the subdomain's own grid, which
    // SWOEXC sets aside while CVMESH runs, differs from it in size, offset
    // and extent. XCGMIN to YCGMAX hold the extent of the global grid's wet
    // points, as CVMESH expects. The arguments KGRPNT, XCGRID and YCGRID
    // hold the global grid moved by some metres, which SWOEXC must not use.
    std::mt19937 rng(1148);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    differential::CurvilinearGrid islands = differential::curved_grid(10, 8);
    differential::set_mask(islands, differential::islands_and_holes());
    differential::CurvilinearGrid polar = differential::polar_grid(4, 12, 0.5);
    differential::set_mask(polar, differential::random_kgrpnt(rng, 4, 12, 0.85));
    ASSERT_GT(polar.ngrbnd, 0);
    const std::array grids{differential::curved_grid(9, 7), islands, polar};

    int inside = 0;
    int outside = 0;
    int frames = 0;
    int offsets = 0;
    for (const differential::CurvilinearGrid& g : grids) {
        model::Modules global{};
        differential::set_grid(global, g);
        const model::MParall& extent = global.m_parall;
        const std::vector<PointSet> sets = point_sets(g, rng, 240);
        std::vector<float> moved_x = g.xcgrid;
        std::vector<float> moved_y = g.ycgrid;
        for (std::size_t k = 0; k < moved_x.size(); ++k) {
            moved_x[k] += 37.F;
            moved_y[k] -= 23.F;
        }
        for (const PointSet& s : sets) {
            model::Modules m{};
            testing::set_quantities(m);
            m.swcomm2.optg = 3;
            model::Swcomm3& c3 = m.swcomm3;
            model::MParall& par = m.m_parall;
            c3.mxc = pick(2, 9);
            c3.myc = pick(2, 9);
            c3.mcgrd = pick(2, 60);
            c3.ngrbnd = pick(0, 40);
            par.mxf = pick(0, 2) == 0 ? 1 : pick(2, 6);
            par.myf = pick(0, 2) == 0 ? 1 : pick(2, 6);
            // The subdomain's extent, the middle of the global one.
            const float wx = extent.xclmax - extent.xclmin;
            const float wy = extent.yclmax - extent.yclmin;
            par.xclmin = extent.xclmin + (0.25F * wx);
            par.yclmin = extent.yclmin + (0.25F * wy);
            par.xclmax = extent.xclmax - (0.25F * wx);
            par.yclmax = extent.yclmax - (0.25F * wy);
            c3.xcgmin = extent.xclmin;
            c3.xcgmax = extent.xclmax;
            c3.ycgmin = extent.yclmin;
            c3.ycgmax = extent.yclmax;
            par.mxcgl = g.mxc;
            par.mycgl = g.myc;
            par.mcgrdgl = *std::max_element(g.kgrpnt.begin(), g.kgrpnt.end());
            par.ngrbgl = g.ngrbnd;
            par.kgrpgl.allocate({g.mxc, g.myc});
            par.xgrdgl.allocate({g.mxc, g.myc});
            par.ygrdgl.allocate({g.mxc, g.myc});
            std::copy(g.kgrpnt.begin(), g.kgrpnt.end(), par.kgrpgl.data());
            std::copy(g.xcgrid.begin(), g.xcgrid.end(), par.xgrdgl.data());
            std::copy(g.ycgrid.begin(), g.ycgrid.end(), par.ygrdgl.data());
            par.kgrbgl.allocate({static_cast<int>(g.kgrbnd.size())});
            std::copy(g.kgrbnd.begin(), g.kgrbnd.end(), par.kgrbgl.data());
            auto& c1 = m.swcomm1;
            for (float* v : {&c1.alpq, &c1.cospq, &c1.sinpq, &c1.xpq, &c1.ypq, &c1.xqlen, &c1.yqlen,
                             &c1.xqp, &c1.yqp, &m.ocpcomm3.dxq, &m.ocpcomm3.dyq}) {
                *v = unit(rng);
            }

            const auto n = static_cast<std::size_t>(s.mip);
            std::vector<float> xp = s.xp;
            std::vector<float> yp = s.yp;
            std::vector<float> xc(n, 0.5F);
            std::vector<float> yc(n, 0.5F);
            auto xp_ref = xp;
            auto yp_ref = yp;
            auto xc_ref = xc;
            auto yc_ref = yc;
            const auto cross = std::make_unique<bool[]>(4 * n);
            const std::vector<int> cross_ref(4 * n, 0);
            const int mip = s.mip;
            differential::store(m);
            fortran::Io io;

            swoexc(m, io, s.pstype, s.opi.data(), s.opr.data(), s.x.data(), s.y.data(), mip,
                   xp.data(), yp.data(), xc.data(), yc.data(), g.kgrpnt.data(), moved_x.data(),
                   moved_y.data(), cross.get());
            swoexc_(&s.pstype, s.opi.data(), s.opr.data(), s.x.data(), s.y.data(), &mip,
                    xp_ref.data(), yp_ref.data(), xc_ref.data(), yc_ref.data(), g.kgrpnt.data(),
                    moved_x.data(), moved_y.data(), cross_ref.data(), 1);

            const std::string what = std::string("pstype ") + s.pstype + ", mxc " +
                                     std::to_string(g.mxc) + ", mxf " + std::to_string(par.mxf) +
                                     ", myf " + std::to_string(par.myf);
            EXPECT_EQ(differential::mismatches<float>(xp, xp_ref), "") << what;
            EXPECT_EQ(differential::mismatches<float>(yp, yp_ref), "") << what;
            EXPECT_EQ(differential::mismatches<float>(xc, xc_ref), "") << what;
            EXPECT_EQ(differential::mismatches<float>(yc, yc_ref), "") << what;
            model::Modules after{};
            differential::load(after);
            const std::vector<std::string> differences = differential::differences(m, after);
            EXPECT_TRUE(differences.empty()) << what << ": " << differences[0];

            const float missing = -99.F - static_cast<float>(par.mxf) + 1.F;
            for (const float v : xc_ref) {
                ++(v == missing ? outside : inside);
            }
            frames += static_cast<int>(s.pstype == 'F');
            offsets += static_cast<int>(par.mxf != 1 || par.myf != 1);
        }
    }
    EXPECT_GT(inside, 3000);
    EXPECT_GT(outside, 1200);
    EXPECT_GT(frames, 100);
    EXPECT_GT(offsets, 500);
}

}  // namespace
}  // namespace barracuda::swan
