// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INMESH against the reference, on the outlines that CGBOUN draws around
// regular grids at an angle, curved grids with random islands and holes, and
// polar grids that turn almost full circle, and on outlines edited by hand:
// with gaps, negative entries, no last separator, a leading separator, and
// outlines reordered, reversed, split or started elsewhere.
// Points lie on grid points, directly above and below them and just beside
// them, at cell centres, scattered over and around the grid, and on and
// just outside the edges of the extent of the wet points, which is also
// narrowed so that points inside the outline fall outside it. The test
// compares the result and the module state.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/curvilinear_grids.hpp"
#include "grid/inmesh.hpp"
#include "grid/random_grids.hpp"
#include "support/modules_bridge.hpp"

extern "C" int inmesh_(const float* xp, const float* yp, const float* xcgrid, const float* ycgrid,
                       const int* kgrbnd);

namespace barracuda::swan {
namespace {

using differential::CurvilinearGrid;
using differential::Outline;

constexpr float kInfinity = std::numeric_limits<float>::infinity();

// The trials on one grid and outline, with the module state compared at the
// end.
class Trials {
public:
    // The outline is kgrbnd with ngrbnd pairs. The extent of the wet points
    // is narrowed on each side by the fraction narrow of its width.
    Trials(const CurvilinearGrid& g, std::vector<int> kgrbnd, int ngrbnd, float narrow)
        : g_(g), kgrbnd_(std::move(kgrbnd)) {
        differential::set_grid(m_, g);
        m_.swcomm3.ngrbnd = ngrbnd;
        model::MParall& par = m_.m_parall;
        const float wx = narrow * (par.xclmax - par.xclmin);
        const float wy = narrow * (par.yclmax - par.yclmin);
        par.xclmin = par.xclmin + wx;
        par.xclmax = par.xclmax - wx;
        par.yclmin = par.yclmin + wy;
        par.yclmax = par.yclmax - wy;
        differential::store(m_);
    }
    Trials(const Trials&) = delete;
    Trials& operator=(const Trials&) = delete;
    Trials(Trials&&) = delete;
    Trials& operator=(Trials&&) = delete;
    ~Trials() {
        model::Modules after{};
        differential::load(after);
        const std::vector<std::string> differences = differential::differences(m_, after);
        EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
    }

    void run(float xp, float yp, const std::string& what) {
        const bool port =
            inmesh(m_, io_, xp, yp, g_.xcgrid.data(), g_.ycgrid.data(), kgrbnd_.data());
        const int ref = inmesh_(&xp, &yp, g_.xcgrid.data(), g_.ycgrid.data(), kgrbnd_.data());
        EXPECT_EQ(static_cast<int>(port), ref)
            << what << ", point " << xp << " " << yp << ", mxc " << g_.mxc << " myc " << g_.myc
            << ", ngrbnd " << m_.swcomm3.ngrbnd;
        if (ref != 0) {
            ++inside_;
        } else {
            ++outside_;
        }
    }

    [[nodiscard]] const model::MParall& extent() const { return m_.m_parall; }
    [[nodiscard]] int inside() const { return inside_; }
    [[nodiscard]] int outside() const { return outside_; }

private:
    const CurvilinearGrid& g_;
    std::vector<int> kgrbnd_;
    model::Modules m_{};
    fortran::Io io_;
    int inside_ = 0;
    int outside_ = 0;
};

// Runs the standard set of points on a grid.
void run_points(Trials& trials, const CurvilinearGrid& g, std::mt19937& rng,
                const std::string& what) {
    const auto [xmin, xmax] = std::minmax_element(g.xcgrid.begin(), g.xcgrid.end());
    const auto [ymin, ymax] = std::minmax_element(g.ycgrid.begin(), g.ycgrid.end());
    const float wx = *xmax - *xmin;
    const float wy = *ymax - *ymin;
    // Of the order of the height of a cell.
    const float h = wy / static_cast<float>(std::max(g.mxc, g.myc));

    for (int iy = 1; iy <= g.myc; ++iy) {
        for (int ix = 1; ix <= g.mxc; ++ix) {
            // The ray from a point directly above or below a grid point
            // meets the outline at the end of its segments.
            const float x = g.x(ix, iy);
            const float y = g.y(ix, iy);
            for (const float dy : {0.F, -0.001F, 0.001F, -0.05F, 0.05F, -0.4F, 0.4F, -1.3F}) {
                trials.run(x, y + (dy * h), what + ", on, above or below a grid point");
            }
            trials.run(std::nextafter(x, -kInfinity), y - (0.05F * h),
                       what + ", just left of a grid point");
            trials.run(std::nextafter(x, kInfinity), y - (0.05F * h),
                       what + ", just right of a grid point");
            if (ix < g.mxc && iy < g.myc) {
                const float xp =
                    0.25F * (g.x(ix, iy) + g.x(ix + 1, iy) + g.x(ix, iy + 1) + g.x(ix + 1, iy + 1));
                const float yp =
                    0.25F * (g.y(ix, iy) + g.y(ix + 1, iy) + g.y(ix, iy + 1) + g.y(ix + 1, iy + 1));
                trials.run(xp, yp, what + ", cell centre");
            }
        }
    }

    std::uniform_real_distribution<float> px(*xmin - (0.2F * wx), *xmax + (0.2F * wx));
    std::uniform_real_distribution<float> py(*ymin - (0.2F * wy), *ymax + (0.2F * wy));
    for (int k = 0; k < 200; ++k) {
        const float xp = px(rng);
        const float yp = py(rng);
        trials.run(xp, yp, what + ", scattered");
    }

    const model::MParall& e = trials.extent();
    std::uniform_real_distribution<float> u(0.F, 1.F);
    for (int k = 0; k < 20; ++k) {
        const float xs = e.xclmin + (u(rng) * (e.xclmax - e.xclmin));
        const float ys = e.yclmin + (u(rng) * (e.yclmax - e.yclmin));
        trials.run(e.xclmin, ys, what + ", on the left of the extent");
        trials.run(e.xclmax, ys, what + ", on the right of the extent");
        trials.run(xs, e.yclmin, what + ", on the bottom of the extent");
        trials.run(xs, e.yclmax, what + ", on the top of the extent");
        trials.run(std::nextafter(e.xclmin, -kInfinity), ys, what + ", left of the extent");
        trials.run(std::nextafter(e.xclmax, kInfinity), ys, what + ", right of the extent");
        trials.run(xs, std::nextafter(e.yclmin, -kInfinity), what + ", below the extent");
        trials.run(xs, std::nextafter(e.yclmax, kInfinity), what + ", above the extent");
    }
}

// Runs the standard set of points on a grid and its outline, with the extent
// of the wet points as it is and narrowed; adds the trials' counts.
void run_grid(const CurvilinearGrid& g, std::mt19937& rng, const std::string& what, int& inside,
              int& outside) {
    ASSERT_GT(g.ngrbnd, 0) << what;
    for (const float narrow : {0.F, 0.2F}) {
        Trials trials(g, g.kgrbnd, g.ngrbnd, narrow);
        run_points(trials, g, rng, what);
        inside += trials.inside();
        outside += trials.outside();
    }
}

TEST(Inmesh, RegularGridsAtAnAngle) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int inside = 0;
    int outside = 0;
    for (const double alpha : {0., 30., -125., 90.}) {
        for (const auto& [mxc, myc] : {std::pair{2, 2}, std::pair{6, 4}, std::pair{3, 9}}) {
            const double a = alpha * std::numbers::pi / 180.;
            const CurvilinearGrid g = differential::make_grid(mxc, myc, [a](int ix, int iy) {
                const double xg = 250. * (ix - 1);
                const double yg = 400. * (iy - 1);
                return std::pair{1200. + (xg * std::cos(a)) - (yg * std::sin(a)),
                                 -300. + (xg * std::sin(a)) + (yg * std::cos(a))};
            });
            run_grid(g, rng, "regular", inside, outside);
        }
    }
    EXPECT_GT(inside, 2000);
    EXPECT_GT(outside, 2000);
}

TEST(Inmesh, CurvedGridsWithIslandsAndHoles) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int inside = 0;
    int outside = 0;
    for (const auto& [mxc, myc] : {std::pair{5, 5}, std::pair{9, 7}, std::pair{12, 10}}) {
        CurvilinearGrid g = differential::curved_grid(mxc, myc);
        for (const double wet : {1.0, 0.9, 0.8, 0.6}) {
            differential::set_mask(g, differential::random_kgrpnt(rng, mxc, myc, wet));
            if (g.ngrbnd > 0) {
                run_grid(g, rng, "curved, random mask", inside, outside);
            }
        }
    }
    CurvilinearGrid g = differential::curved_grid(10, 8);
    differential::set_mask(g, differential::islands_and_holes());
    run_grid(g, rng, "curved, islands and holes", inside, outside);
    EXPECT_GT(inside, 5000);
    EXPECT_GT(outside, 5000);
}

TEST(Inmesh, PolarGrids) {
    // Annular sectors that turn through more than 300 degrees, so that a ray
    // meets the outline up to four times, with and without a random mask.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int inside = 0;
    int outside = 0;
    for (const auto& [mxc, myc, dt] : {std::tuple{4, 12, 0.5}, std::tuple{6, 9, 0.7}}) {
        CurvilinearGrid g = differential::polar_grid(mxc, myc, dt);
        run_grid(g, rng, "polar", inside, outside);
        differential::set_mask(g, differential::random_kgrpnt(rng, mxc, myc, 0.85));
        if (g.ngrbnd > 0) {
            run_grid(g, rng, "polar, random mask", inside, outside);
        }
    }
    EXPECT_GT(inside, 1000);
    EXPECT_GT(outside, 1000);
}

void run_edited(const CurvilinearGrid& g, const std::vector<Outline>& outlines, bool last_separator,
                std::mt19937& rng, const std::string& what, int& inside, int& outside) {
    const std::vector<int> kgrbnd = differential::join(outlines, last_separator);
    const int ngrbnd = static_cast<int>(kgrbnd.size() / 2);
    Trials trials(g, kgrbnd, ngrbnd, 0.F);
    run_points(trials, g, rng, what);
    inside += trials.inside();
    outside += trials.outside();
}

TEST(Inmesh, OutlinesEditedByHand) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int inside = 0;
    int outside = 0;
    const CurvilinearGrid curved = [] {
        CurvilinearGrid g = differential::curved_grid(10, 8);
        differential::set_mask(g, differential::islands_and_holes());
        return g;
    }();
    const CurvilinearGrid polar = differential::polar_grid(4, 12, 0.5);
    for (const CurvilinearGrid* g : {&curved, &polar}) {
        const std::vector<Outline> drawn = differential::split(g->kgrbnd, g->ngrbnd);
        const auto end = g->kgrbnd.begin() + (2 * static_cast<std::ptrdiff_t>(g->ngrbnd));
        ASSERT_EQ(differential::join(drawn, true), std::vector<int>(g->kgrbnd.begin(), end));
        run_edited(*g, drawn, false, rng, "without the last separator", inside, outside);

        std::vector<Outline> edited;
        for (const Outline& outline : drawn) {
            Outline gaps;
            for (std::size_t n = 0; n < outline.size(); ++n) {
                if (n % 4 != 2) {
                    gaps.push_back(outline[n]);
                }
            }
            edited.push_back(gaps);
        }
        run_edited(*g, edited, true, rng, "with gaps", inside, outside);

        edited = drawn;
        for (Outline& outline : edited) {
            for (std::size_t n = 1; n < outline.size(); n += 5) {
                outline[n].first = -outline[n].first;
            }
        }
        edited[0].insert(edited[0].begin(), std::pair{-1, 1});
        run_edited(*g, edited, true, rng, "with negative entries", inside, outside);

        edited = drawn;
        edited.insert(edited.begin(), Outline{});
        run_edited(*g, edited, true, rng, "with a leading separator", inside, outside);

        edited.assign(drawn.rbegin(), drawn.rend());
        run_edited(*g, edited, true, rng, "in reverse order", inside, outside);

        edited = drawn;
        for (Outline& outline : edited) {
            std::reverse(outline.begin(), outline.end());
        }
        run_edited(*g, edited, true, rng, "each reversed", inside, outside);

        edited = drawn;
        for (Outline& outline : edited) {
            std::rotate(outline.begin(),
                        outline.begin() + static_cast<std::ptrdiff_t>(
                                              std::min<std::size_t>(2, outline.size() - 1)),
                        outline.end());
        }
        run_edited(*g, edited, true, rng, "each started at its third point", inside, outside);

        // Each outline split in two at its middle, so that the ray meets
        // segments that join the last point of one outline to the first
        // point of the next.
        edited.clear();
        for (const Outline& outline : drawn) {
            const auto middle = outline.begin() + static_cast<std::ptrdiff_t>(outline.size() / 2);
            edited.emplace_back(outline.begin(), middle);
            edited.emplace_back(middle, outline.end());
        }
        run_edited(*g, edited, true, rng, "each split in two", inside, outside);
    }
    EXPECT_GT(inside, 5000);
    EXPECT_GT(outside, 5000);
}

}  // namespace
}  // namespace barracuda::swan
