// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CVMESH against the reference, on regular grids at an angle, curved grids
// and jittered grids, with and without random masks, islands and holes, on
// polar grids that turn almost full circle, with and without a pole, on
// outlines edited by hand, and on 1-D grids.
// Points lie on grid points and just beside them, inside cells, scattered
// over and around the grid, and on and beside each segment of the outline,
// at RELLOC beyond the ends of the range that CVMESH accepts, where it
// rounds to an end, and in the middle. So the first attempt finds them, or
// the second finds them from around the nearest wet point, or they lie on
// the outline or outside. The test compares XC, YC and the module state.
// The points on which CVMESH prints a message whatever the test level, which
// cvmesh_paths.hpp tells, are skipped there; the test Messages runs them, and
// CVMESH's test output, comparing everything both sides print.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/curvilinear_grids.hpp"
#include "grid/cvmesh.hpp"
#include "grid/cvmesh_paths.hpp"
#include "grid/random_grids.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

namespace barracuda::swan {
namespace {

using differential::CurvilinearGrid;
using differential::Outline;

using Path = differential::CvmeshPath;

// The points located on a 1-D grid, by each attempt and on the outline;
// those outside; those found by guesses before the first column or row,
// where SWAN's NEWTON reads before the arrays; and those skipped.
struct Counts {
    int oned = 0;
    int first = 0;
    int second = 0;
    int outline = 0;
    int outside = 0;
    int before = 0;
    int skipped = 0;

    Counts& operator+=(const Counts& c) {
        oned += c.oned;
        first += c.first;
        second += c.second;
        outline += c.outline;
        outside += c.outside;
        before += c.before;
        skipped += c.skipped;
        return *this;
    }
};

// The trials on one grid and outline, with the module state compared at the
// end.
class Trials {
public:
    // The outline is kgrbnd with ngrbnd pairs.
    Trials(const CurvilinearGrid& g, std::vector<int> kgrbnd, int ngrbnd, bool oned)
        : g_(g), locator_(g, std::move(kgrbnd), ngrbnd, oned) {
        differential::set_grid(m_, g);
        m_.swcomm3.ngrbnd = ngrbnd;
        m_.swcomm3.oned = oned;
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
        bool before = false;
        const Path path = locator_.locate(xp, yp, before);
        if (path == Path::kSkipped) {
            ++counts_.skipped;
            return;
        }
        float xc_port = 0.5F;
        float yc_port = 0.5F;
        float xc_ref = 0.5F;
        float yc_ref = 0.5F;
        cvmesh(m_, io_, xp, yp, xc_port, yc_port, g_.kgrpnt.data(), locator_.x(), locator_.y(),
               locator_.kgrbnd());
        cvmesh_(&xp, &yp, &xc_ref, &yc_ref, g_.kgrpnt.data(), locator_.x(), locator_.y(),
                locator_.kgrbnd());
        EXPECT_EQ(differential::bits(xc_port), differential::bits(xc_ref))
            << what << ", point " << xp << " " << yp << ", mxc " << g_.mxc << " myc " << g_.myc;
        EXPECT_EQ(differential::bits(yc_port), differential::bits(yc_ref))
            << what << ", point " << xp << " " << yp << ", mxc " << g_.mxc << " myc " << g_.myc;
        if (xc_ref == -99.F) {
            ++counts_.outside;
        } else if (path == Path::kOned) {
            ++counts_.oned;
        } else if (path == Path::kFirst) {
            ++counts_.first;
        } else if (path == Path::kSecond) {
            ++counts_.second;
            counts_.before += static_cast<int>(before);
        } else {
            ++counts_.outline;
        }
    }

    [[nodiscard]] const Counts& counts() const { return counts_; }
    [[nodiscard]] const differential::CvmeshLocator& locator() const { return locator_; }

private:
    const CurvilinearGrid& g_;
    differential::CvmeshLocator locator_;
    model::Modules m_{};
    fortran::Io io_;
    Counts counts_;
};

// Runs the standard set of points on a 2-D grid and its outline.
void run_points(Trials& trials, const CurvilinearGrid& g, std::mt19937& rng,
                const std::string& what) {
    differential::visit_points(
        g, trials.locator(), rng, what,
        [&trials](float xp, float yp, const std::string& where) { trials.run(xp, yp, where); });
}

// Runs the standard set of points on a grid and the outline that CGBOUN
// drew; adds the trials' counts.
void run_grid(const CurvilinearGrid& g, std::mt19937& rng, const std::string& what,
              Counts& counts) {
    ASSERT_GT(g.ngrbnd, 0) << what;
    Trials trials(g, g.kgrbnd, g.ngrbnd, false);
    run_points(trials, g, rng, what);
    counts += trials.counts();
}

TEST(Cvmesh, RegularGridsAtAnAngle) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Counts counts;
    for (const double alpha : {0., 30., -125., 90.}) {
        for (const auto& [mxc, myc] : {std::pair{2, 2}, std::pair{6, 4}, std::pair{3, 9}}) {
            const double a = alpha * std::numbers::pi / 180.;
            CurvilinearGrid g = differential::make_grid(mxc, myc, [a](int ix, int iy) {
                const double xg = 250. * (ix - 1);
                const double yg = 400. * (iy - 1);
                return std::pair{1200. + (xg * std::cos(a)) - (yg * std::sin(a)),
                                 -300. + (xg * std::sin(a)) + (yg * std::cos(a))};
            });
            run_grid(g, rng, "regular", counts);
            differential::set_mask(g, differential::random_kgrpnt(rng, mxc, myc, 0.8));
            if (g.ngrbnd > 0) {
                run_grid(g, rng, "regular, random mask", counts);
            }
        }
    }
    EXPECT_GT(counts.first, 5000);
    EXPECT_GT(counts.outline, 1000);
    EXPECT_GT(counts.outside, 2500);
}

TEST(Cvmesh, CurvedGridsWithIslandsAndHoles) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Counts counts;
    for (const auto& [mxc, myc] : {std::pair{5, 5}, std::pair{9, 7}, std::pair{12, 10}}) {
        CurvilinearGrid g = differential::curved_grid(mxc, myc);
        for (const double wet : {1.0, 0.9, 0.8, 0.6}) {
            differential::set_mask(g, differential::random_kgrpnt(rng, mxc, myc, wet));
            if (g.ngrbnd > 0) {
                run_grid(g, rng, "curved, random mask", counts);
            }
        }
    }
    CurvilinearGrid g = differential::curved_grid(10, 8);
    differential::set_mask(g, differential::islands_and_holes());
    run_grid(g, rng, "curved, islands and holes", counts);
    EXPECT_GT(counts.first, 8000);
    EXPECT_GT(counts.outline, 1000);
    EXPECT_GT(counts.outside, 2000);
}

TEST(Cvmesh, PolarGrids) {
    // Annular sectors that turn through more than 300 degrees, in which the
    // first attempt fails for points far round from the first grid point,
    // and sectors whose first column is a single point, the pole. Near the
    // pole, the second attempt starts from the first column, and some of
    // its guesses lie before it.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Counts counts;
    for (const auto& [mxc, myc, dt] :
         {std::tuple{4, 12, 0.5}, std::tuple{6, 9, 0.7}, std::tuple{5, 6, 0.3}}) {
        CurvilinearGrid g = differential::polar_grid(mxc, myc, dt);
        CurvilinearGrid pole = differential::make_grid(mxc, myc, [dt](int ix, int iy) {
            const double r = 300. * (ix - 1);
            const double t = 0.3 + (dt * (iy - 1));
            return std::pair{r * std::cos(t), r * std::sin(t)};
        });
        run_grid(g, rng, "polar", counts);
        run_grid(pole, rng, "polar with a pole", counts);
        differential::set_mask(g, differential::random_kgrpnt(rng, mxc, myc, 0.85));
        if (g.ngrbnd > 0) {
            run_grid(g, rng, "polar, random mask", counts);
        }
        differential::set_mask(pole, differential::random_kgrpnt(rng, mxc, myc, 0.85));
        if (pole.ngrbnd > 0) {
            run_grid(pole, rng, "polar with a pole, random mask", counts);
        }
    }
    EXPECT_GT(counts.first, 2000);
    EXPECT_GT(counts.second, 2000);
    EXPECT_GT(counts.before, 10);
    EXPECT_GT(counts.outline, 1500);
    EXPECT_GT(counts.outside, 2000);
}

TEST(Cvmesh, JitteredGrids) {
    // Mild jitter, and jitter strong enough to fold cells over, so that the
    // second attempt fails from some guesses and not from others.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Counts counts;
    for (const double jitter : {0.2, 0.5, 0.9}) {
        for (const auto& [mxc, myc] : {std::pair{5, 4}, std::pair{3, 6}, std::pair{9, 9}}) {
            std::uniform_real_distribution<double> shift(-jitter, jitter);
            CurvilinearGrid g = differential::make_grid(mxc, myc, [&](int ix, int iy) {
                return std::pair{100. * (ix - 1 + shift(rng)), 80. * (iy - 1 + shift(rng))};
            });
            run_grid(g, rng, "jittered", counts);
            differential::set_mask(g, differential::random_kgrpnt(rng, mxc, myc, 0.85));
            if (g.ngrbnd > 0) {
                run_grid(g, rng, "jittered, random mask", counts);
            }
        }
    }
    EXPECT_GT(counts.first, 4000);
    EXPECT_GT(counts.second, 1500);
    EXPECT_GT(counts.before, 30);
    EXPECT_GT(counts.outline, 1500);
    EXPECT_GT(counts.outside, 3000);
}

void run_edited(const CurvilinearGrid& g, const std::vector<Outline>& outlines, bool last_separator,
                std::mt19937& rng, const std::string& what, Counts& counts) {
    const std::vector<int> kgrbnd = differential::join(outlines, last_separator);
    Trials trials(g, kgrbnd, static_cast<int>(kgrbnd.size() / 2), false);
    run_points(trials, g, rng, what);
    counts += trials.counts();
}

TEST(Cvmesh, OutlinesEditedByHand) {
    // The edits keep each segment along a grid line, so that a point on one
    // lies next to a wet grid point.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Counts counts;
    const CurvilinearGrid curved = [] {
        CurvilinearGrid g = differential::curved_grid(10, 8);
        differential::set_mask(g, differential::islands_and_holes());
        return g;
    }();
    const CurvilinearGrid polar = differential::polar_grid(4, 12, 0.5);
    for (const CurvilinearGrid* g : {&curved, &polar}) {
        const std::vector<Outline> drawn = differential::split(g->kgrbnd, g->ngrbnd);
        run_edited(*g, drawn, false, rng, "without the last separator", counts);

        // Points dropped where the outline runs straight, so that the points
        // either side of the gap are not adjacent.
        std::vector<Outline> edited;
        for (const Outline& outline : drawn) {
            Outline gaps;
            for (std::size_t n = 0; n < outline.size(); ++n) {
                const bool straight =
                    n > 0 && n + 1 < outline.size() &&
                    outline[n - 1].first + outline[n + 1].first == 2 * outline[n].first &&
                    outline[n - 1].second + outline[n + 1].second == 2 * outline[n].second;
                if (!straight || n % 3 != 1) {
                    gaps.push_back(outline[n]);
                }
            }
            edited.push_back(gaps);
        }
        run_edited(*g, edited, true, rng, "with gaps", counts);

        edited = drawn;
        for (Outline& outline : edited) {
            for (std::size_t n = 1; n < outline.size(); n += 5) {
                outline[n].first = -outline[n].first;
            }
        }
        edited[0].insert(edited[0].begin(), std::pair{-1, 1});
        run_edited(*g, edited, true, rng, "with negative entries", counts);

        edited = drawn;
        edited.insert(edited.begin(), Outline{});
        run_edited(*g, edited, true, rng, "with a leading separator", counts);

        edited.assign(drawn.rbegin(), drawn.rend());
        run_edited(*g, edited, true, rng, "in reverse order", counts);

        edited = drawn;
        for (Outline& outline : edited) {
            std::reverse(outline.begin(), outline.end());
        }
        run_edited(*g, edited, true, rng, "each reversed", counts);

        edited = drawn;
        for (Outline& outline : edited) {
            std::rotate(outline.begin(),
                        outline.begin() + static_cast<std::ptrdiff_t>(
                                              std::min<std::size_t>(2, outline.size() - 1)),
                        outline.end());
        }
        run_edited(*g, edited, true, rng, "each started at its third point", counts);

        // Each outline split in two at its middle, so that segments join the
        // last point of one outline to the first point of the next.
        edited.clear();
        for (const Outline& outline : drawn) {
            const auto middle = outline.begin() + static_cast<std::ptrdiff_t>(outline.size() / 2);
            edited.emplace_back(outline.begin(), middle);
            edited.emplace_back(middle, outline.end());
        }
        run_edited(*g, edited, true, rng, "each split in two", counts);
    }
    EXPECT_GT(counts.first, 8000);
    EXPECT_GT(counts.second, 1500);
    EXPECT_GT(counts.outline, 2000);
    EXPECT_GT(counts.outside, 3500);
}

// A 1-D grid of mxc points from (1500, -800), whose steps of 20 to 300 m
// turn by up to 40 degrees each, with a random mask.
CurvilinearGrid polyline(std::mt19937& rng, int mxc, double wet) {
    std::uniform_real_distribution<double> heading(0., 2. * std::numbers::pi);
    std::uniform_real_distribution<double> bend(-40. * std::numbers::pi / 180.,
                                                40. * std::numbers::pi / 180.);
    std::uniform_real_distribution<double> length(20., 300.);
    CurvilinearGrid g;
    g.mxc = mxc;
    g.myc = 1;
    double x = 1500.;
    double y = -800.;
    double angle = heading(rng);
    for (int ix = 1; ix <= mxc; ++ix) {
        g.xcgrid.push_back(static_cast<float>(x));
        g.ycgrid.push_back(static_cast<float>(y));
        const double step = length(rng);
        x += step * std::cos(angle);
        y += step * std::sin(angle);
        angle += bend(rng);
    }
    g.kgrpnt = differential::random_kgrpnt(rng, mxc, 1, wet);
    return g;
}

TEST(Cvmesh, OneDimensionalGrids) {
    // Points on the grid points, beside the steps, and beyond either end.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> along(-0.2F, 1.2F);
    std::uniform_real_distribution<float> side(-0.3F, 0.3F);
    Counts counts;
    for (int mxc = 2; mxc <= 12; ++mxc) {
        for (const double wet : {1.0, 0.7}) {
            const CurvilinearGrid g = polyline(rng, mxc, wet);
            Trials trials(g, {0, 0}, 0, true);
            for (int ix = 1; ix <= mxc; ++ix) {
                trials.run(g.x(ix, 1), g.y(ix, 1), "1-D, grid point");
                const int jx = ix < mxc ? ix + 1 : ix - 1;
                const float dx = g.x(jx, 1) - g.x(ix, 1);
                const float dy = g.y(jx, 1) - g.y(ix, 1);
                for (int k = 0; k < 5; ++k) {
                    const float r = along(rng);
                    const float s = side(rng);
                    trials.run(g.x(ix, 1) + (r * dx) - (s * dy), g.y(ix, 1) + (r * dy) + (s * dx),
                               "1-D, beside a step");
                }
                if (ix == 1 || ix == mxc) {
                    trials.run(g.x(ix, 1) - (0.5F * dx), g.y(ix, 1) - (0.5F * dy),
                               "1-D, beyond an end");
                }
            }
            counts += trials.counts();
        }
    }
    EXPECT_GT(counts.oned, 300);
    EXPECT_GT(counts.outside, 150);
}

// CVMESH on the points of a grid, compared with everything both sides print,
// at test level itest and INTES intes. Each of messages must be among what the
// port printed, so that a case cannot pass without reaching them.
std::string printed(const std::string& label, const CurvilinearGrid& g, bool oned,
                    const std::vector<std::pair<float, float>>& points, int itest, int intes,
                    const std::vector<std::string>& messages) {
    const differential::CvmeshLocator locator(g, oned ? std::vector<int>{0, 0} : g.kgrbnd,
                                              oned ? 0 : g.ngrbnd, oned);
    // After a second attempt that fails, CVMESH checks a grid point up to one
    // past the last column and row, which SWAN reads beyond KGRPNT. Zeros
    // there make the reference read the port's 0.
    std::vector<int> kgrpnt = g.kgrpnt;
    kgrpnt.resize(kgrpnt.size() + static_cast<std::size_t>(g.mxc) + 1, 0);
    model::Modules m{};
    model::Modules port_after{};
    model::Modules ref_after{};
    std::vector<float> port(2 * points.size());
    std::vector<float> ref(2 * points.size());
    std::filesystem::path port_dir;
    differential::sides::Case c;
    c.setup = [&] {
        differential::set_grid(m, g);
        m.swcomm3.oned = oned;
        m.ocpcomm4.printf = differential::sides::kPrintUnit;
        m.ocpcomm4.prtest = differential::sides::kPrintUnit;
        m.ocpcomm4.itest = itest;
        m.swcomm4.intes = intes;
    };
    c.reference = [&] {
        differential::store(m);
        for (std::size_t i = 0; i < points.size(); ++i) {
            const float xp = points[i].first;
            const float yp = points[i].second;
            cvmesh_(&xp, &yp, &ref[2 * i], &ref[(2 * i) + 1], kgrpnt.data(), locator.x(),
                    locator.y(), locator.kgrbnd());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_dir = std::filesystem::current_path();
        port_after = m;
        for (std::size_t i = 0; i < points.size(); ++i) {
            cvmesh(port_after, io, points[i].first, points[i].second, port[2 * i],
                   port[(2 * i) + 1], kgrpnt.data(), locator.x(), locator.y(), locator.kgrbnd());
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        for (std::size_t i = 0; i < port.size(); ++i) {
            if (differential::bits(port[i]) != differential::bits(ref[i])) {
                const auto& [xp, yp] = points[i / 2];
                report += std::format("point {} {}: {} {}, reference {}\n", xp, yp,
                                      i % 2 == 0 ? "XC" : "YC", port[i], ref[i]);
            }
        }
        const std::string out = differential::io::file_bytes(
            (port_dir / ("fort." + std::to_string(differential::sides::kPrintUnit))).string());
        for (const std::string& message : messages) {
            if (out.find(message) == std::string::npos) {
                report += "never printed: " + message + "\n";
            }
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

// Every nth point of the standard set on g.
std::vector<std::pair<float, float>> every(int n, const CurvilinearGrid& g) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const differential::CvmeshLocator locator(g, g.kgrbnd, g.ngrbnd, false);
    std::vector<std::pair<float, float>> points;
    int k = 0;
    differential::visit_points(g, locator, rng, "", [&](float xp, float yp, const std::string&) {
        if (k++ % n == 0) {
            points.emplace_back(xp, yp);
        }
    });
    return points;
}

TEST(Cvmesh, Messages) {
    // The points that the other tests skip, on which CVMESH prints whatever
    // the test level: where the second attempt fails, which strongly
    // jittered and polar grids give, and where the cell's lower left corner
    // is dry, which masks give. Then the test output of each attempt and of
    // the outline, on fewer points, as NEWTON prints each iteration.
    const std::string fails = " search for point with location ";
    const std::string dry = " is not active";
    // The first or second attempt finds the point, or at ITEST 120 and up
    // starts the second.
    const std::string found = "), (XC,YC)=(";
    const std::string outline = ") is on the boundary, (XC,YC)=(";
    const std::string outside = ") is outside grid";
    const std::string second = " CVMESH 2nd attempt, (XP,YP)=";
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<double> shift(-0.9, 0.9);
    CurvilinearGrid jittered = differential::make_grid(9, 9, [&](int ix, int iy) {
        return std::pair{100. * (ix - 1 + shift(rng)), 80. * (iy - 1 + shift(rng))};
    });
    differential::set_mask(jittered, differential::random_kgrpnt(rng, 9, 9, 0.85));
    CurvilinearGrid curved = differential::curved_grid(10, 8);
    differential::set_mask(curved, differential::islands_and_holes());
    const CurvilinearGrid polar = differential::polar_grid(4, 12, 0.5);

    EXPECT_EQ(printed("jittered", jittered, false, every(1, jittered), 0, 0, {fails, dry}), "");
    EXPECT_EQ(printed("curved", curved, false, every(1, curved), 0, 0, {fails, dry}), "");
    // Here dry also comes from the point past the last column or row.
    EXPECT_EQ(printed("polar", polar, false, every(1, polar), 0, 0, {fails, dry}), "");
    EXPECT_EQ(printed("curved-intes", curved, false, every(1, curved), 0, 20,
                      {dry, found, outline, outside}),
              "");
    EXPECT_EQ(
        printed("jittered-itest-120", jittered, false, every(8, jittered), 120, 0, {fails, second}),
        "");
    EXPECT_EQ(printed("polar-itest-150", polar, false, every(8, polar), 150, 0,
                      {outline, outside, second}),
              "");

    // A 1-D grid, on which only points beyond the grid print.
    CurvilinearGrid line;
    line.mxc = 6;
    line.myc = 1;
    for (int ix = 1; ix <= line.mxc; ++ix) {
        line.xcgrid.push_back(150.F * static_cast<float>(ix - 1));
        line.ycgrid.push_back(20.F * static_cast<float>((ix - 1) * (ix - 1)));
    }
    line.kgrpnt = {2, 3, 1, 4, 5, 6};
    std::vector<std::pair<float, float>> points;
    for (int ix = 1; ix <= line.mxc; ++ix) {
        points.emplace_back(line.x(ix, 1), line.y(ix, 1) + 5.F);
        points.emplace_back(line.x(ix, 1) - 400.F, line.y(ix, 1));
    }
    EXPECT_EQ(printed("oned", line, true, points, 0, 20, {outside}), "");
    EXPECT_EQ(printed("oned-itest", line, true, points, 150, 0, {outside}), "");
}

}  // namespace
}  // namespace barracuda::swan
