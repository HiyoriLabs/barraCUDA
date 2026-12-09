// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NEWTON against the reference, on regular grids at an angle, smoothly
// curved grids, polar grids with and without a pole at their first column,
// jittered grids whose cells fold over, and grids with a collapsed cell,
// some over 1000 cells long so that the first step from a singular
// Jacobian ends inside them.
// Points lie on grid points, at cell centres, scattered over and around the
// grid, and outside it, so that the iteration converges, stalls at an edge
// or runs out of iterations; a singular Jacobian keeps the previous step.
// Guesses start at (1,1) as in CVMESH's first attempt, at random, at the
// upper edges, and 0.2 off a grid point as in its later attempts, including
// guesses below 1 that make SWAN read XCGRID(0,J). The test compares XC,
// YC, ITER, FIND and the module state.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/newton.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void newton_(const float* xp, const float* yp, const float* xcgrid, const float* ycgrid,
                        const int* mxitnr, int* iter, float* xc, float* yc, int* find);

namespace barracuda::swan {
namespace {

struct Grid {
    int mxc = 0;
    int myc = 0;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;

    [[nodiscard]] std::size_t at(int ix, int iy) const {
        return static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1);
    }
    [[nodiscard]] float x(int ix, int iy) const { return xcgrid[at(ix, iy)]; }
    [[nodiscard]] float y(int ix, int iy) const { return ycgrid[at(ix, iy)]; }
};

Grid make_grid(int mxc, int myc, const std::function<std::pair<double, double>(int, int)>& f) {
    Grid g;
    g.mxc = mxc;
    g.myc = myc;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const auto [x, y] = f(ix, iy);
            g.xcgrid.push_back(static_cast<float>(x));
            g.ycgrid.push_back(static_cast<float>(y));
        }
    }
    return g;
}

// The trials on one grid, with the module state compared at the end.
class Trials {
public:
    explicit Trials(const Grid& g) : g_(g) {
        m_.swcomm3.mxc = g.mxc;
        m_.swcomm3.myc = g.myc;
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

    // Runs NEWTON from (xc, yc); returns whether the reference found the
    // point.
    bool run(float xp, float yp, float xc, float yc, int mxitnr, const std::string& what) {
        float xc_port = xc;
        float yc_port = yc;
        float xc_ref = xc;
        float yc_ref = yc;
        int iter_port = -5;
        int iter_ref = -5;
        bool find_port = true;
        int find_ref = 1;
        newton(m_, io_, xp, yp, g_.xcgrid.data(), g_.ycgrid.data(), mxitnr, iter_port, xc_port,
               yc_port, find_port);
        newton_(&xp, &yp, g_.xcgrid.data(), g_.ycgrid.data(), &mxitnr, &iter_ref, &xc_ref, &yc_ref,
                &find_ref);
        std::ostringstream where;
        where << what << ", point " << xp << " " << yp << ", guess " << xc << " " << yc
              << ", mxitnr " << mxitnr << ", mxc " << g_.mxc << " myc " << g_.myc;
        EXPECT_EQ(differential::bits(xc_port), differential::bits(xc_ref)) << where.str();
        EXPECT_EQ(differential::bits(yc_port), differential::bits(yc_ref)) << where.str();
        EXPECT_EQ(iter_port, iter_ref) << where.str();
        EXPECT_EQ(static_cast<int>(find_port), find_ref) << where.str();
        if (find_ref != 0) {
            ++found_;
        } else {
            ++missed_;
        }
        return find_ref != 0;
    }

    [[nodiscard]] int found() const { return found_; }
    [[nodiscard]] int missed() const { return missed_; }

private:
    const Grid& g_;
    model::Modules m_{};
    fortran::Io io_;
    int found_ = 0;
    int missed_ = 0;
};

// The guesses CVMESH makes around grid point (ix, iy) that keep SWAN's
// first iteration on defined elements: XC below 1 reads XCGRID(0,J1) and
// XCGRID(0,J2), which lie in the array only for J1 >= 2, and YC below 1
// reads before the array.
std::vector<std::pair<float, float>> corner_guesses(const Grid& g, int ix, int iy) {
    std::vector<std::pair<float, float>> guesses;
    for (const auto& [sx, sy] : {std::pair{0.2F, 0.2F}, std::pair{-0.2F, 0.2F},
                                 std::pair{-0.2F, -0.2F}, std::pair{0.2F, -0.2F}}) {
        const float xc = static_cast<float>(ix) + sx;
        const float yc = static_cast<float>(iy) + sy;
        int j1 = static_cast<int>(yc);
        if (j1 == g.myc) {
            j1 = j1 - 1;
        }
        if (yc < 1.F || (xc < 1.F && j1 < 2)) {
            continue;
        }
        guesses.emplace_back(xc, yc);
    }
    return guesses;
}

// Runs the standard set of trials on a grid; returns the trials' counts.
std::pair<int, int> run_trials(std::mt19937& rng, const Grid& g, const std::string& what) {
    Trials trials(g);
    float xmin = g.xcgrid[0];
    float xmax = xmin;
    float ymin = g.ycgrid[0];
    float ymax = ymin;
    for (std::size_t n = 0; n < g.xcgrid.size(); ++n) {
        xmin = std::fmin(xmin, g.xcgrid[n]);
        xmax = std::fmax(xmax, g.xcgrid[n]);
        ymin = std::fmin(ymin, g.ycgrid[n]);
        ymax = std::fmax(ymax, g.ycgrid[n]);
    }
    const float wx = xmax - xmin;
    const float wy = ymax - ymin;
    std::uniform_real_distribution<float> px(xmin - (0.2F * wx), xmax + (0.2F * wx));
    std::uniform_real_distribution<float> py(ymin - (0.2F * wy), ymax + (0.2F * wy));
    std::uniform_real_distribution<float> gx(1.F, static_cast<float>(g.mxc) + 0.99F);
    std::uniform_real_distribution<float> gy(1.F, static_cast<float>(g.myc) + 0.99F);

    for (int iy = 1; iy <= g.myc; ++iy) {
        for (int ix = 1; ix <= g.mxc; ++ix) {
            // A grid point from CVMESH's first guess, and from the guesses
            // around a neighbour.
            trials.run(g.x(ix, iy), g.y(ix, iy), 1.F, 1.F, 5, what + ", grid point");
            const int nx = ix < g.mxc ? ix + 1 : ix - 1;
            for (const auto& [xc, yc] : corner_guesses(g, nx, iy)) {
                trials.run(g.x(ix, iy), g.y(ix, iy), xc, yc, 20, what + ", grid point, corner");
            }
            if (ix < g.mxc && iy < g.myc) {
                const float xp =
                    0.25F * (g.x(ix, iy) + g.x(ix + 1, iy) + g.x(ix, iy + 1) + g.x(ix + 1, iy + 1));
                const float yp =
                    0.25F * (g.y(ix, iy) + g.y(ix + 1, iy) + g.y(ix, iy + 1) + g.y(ix + 1, iy + 1));
                trials.run(xp, yp, 1.F, 1.F, 5, what + ", cell centre");
                for (const auto& [xc, yc] : corner_guesses(g, ix, iy)) {
                    trials.run(xp, yp, xc, yc, 20, what + ", cell centre, corner");
                }
            }
        }
    }
    for (int k = 0; k < 40; ++k) {
        const float xp = px(rng);
        const float yp = py(rng);
        const float xc1 = gx(rng);
        const float yc1 = gy(rng);
        const float xc2 = gx(rng);
        const float yc2 = gy(rng);
        trials.run(xp, yp, 1.F, 1.F, 5, what + ", scattered");
        trials.run(xp, yp, xc1, yc1, 20, what + ", scattered, random guess");
        trials.run(xp, yp, static_cast<float>(g.mxc), static_cast<float>(g.myc), 20,
                   what + ", scattered, upper corner");
        trials.run(xp, yp, static_cast<float>(g.mxc) + 0.5F, 1.5F, 20,
                   what + ", scattered, beyond the last column");
        trials.run(xp, yp, xc2, yc2, k % 3, what + ", scattered, few iterations");
    }
    return {trials.found(), trials.missed()};
}

TEST(Newton, RegularGridsAtAnAngle) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int found = 0;
    int missed = 0;
    for (const double alpha : {0., 30., -125., 90.}) {
        for (const auto& [mxc, myc] : {std::pair{2, 2}, std::pair{6, 4}, std::pair{3, 9}}) {
            const double a = alpha * std::numbers::pi / 180.;
            const Grid g = make_grid(mxc, myc, [a](int ix, int iy) {
                const double xg = 250. * (ix - 1);
                const double yg = 400. * (iy - 1);
                return std::pair{1200. + (xg * std::cos(a)) - (yg * std::sin(a)),
                                 -300. + (xg * std::sin(a)) + (yg * std::cos(a))};
            });
            const auto [f, n] = run_trials(rng, g, "regular");
            found += f;
            missed += n;
        }
    }
    EXPECT_GT(found, 500);
    EXPECT_GT(missed, 500);
}

TEST(Newton, CurvedGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int found = 0;
    int missed = 0;
    for (const auto& [mxc, myc] : {std::pair{5, 5}, std::pair{8, 3}, std::pair{4, 7}}) {
        const Grid g = make_grid(mxc, myc, [mxc, myc](int ix, int iy) {
            const double u = static_cast<double>(ix - 1) / (mxc - 1);
            const double v = static_cast<double>(iy - 1) / (myc - 1);
            return std::pair{(3000. * u) + (400. * std::sin(2.5 * v)) + (150. * u * v),
                             (2000. * v) + (300. * std::sin(3. * u)) + (500. * u)};
        });
        const auto [f, n] = run_trials(rng, g, "curved");
        found += f;
        missed += n;
    }
    EXPECT_GT(found, 200);
    EXPECT_GT(missed, 200);
}

TEST(Newton, PolarGrids) {
    // An annular sector, and one whose first column is a single point.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int found = 0;
    int missed = 0;
    for (const double r0 : {500., 0.}) {
        for (const auto& [mxc, myc] : {std::pair{4, 6}, std::pair{7, 3}}) {
            const Grid g = make_grid(mxc, myc, [r0](int ix, int iy) {
                const double r = r0 + (300. * (ix - 1));
                const double t = 0.3 + (0.25 * (iy - 1));
                return std::pair{r * std::cos(t), r * std::sin(t)};
            });
            const auto [f, n] = run_trials(rng, g, r0 > 0. ? "polar" : "polar with a pole");
            found += f;
            missed += n;
        }
    }
    EXPECT_GT(found, 200);
    EXPECT_GT(missed, 200);
}

TEST(Newton, JitteredGrids) {
    // Mild jitter, and jitter strong enough to fold cells over.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int found = 0;
    int missed = 0;
    for (const double jitter : {0.2, 0.9}) {
        for (const auto& [mxc, myc] : {std::pair{5, 4}, std::pair{3, 6}, std::pair{9, 9}}) {
            std::uniform_real_distribution<double> shift(-jitter, jitter);
            const Grid g = make_grid(mxc, myc, [&](int ix, int iy) {
                return std::pair{100. * (ix - 1 + shift(rng)), 80. * (iy - 1 + shift(rng))};
            });
            const auto [f, n] = run_trials(rng, g, "jittered");
            found += f;
            missed += n;
        }
    }
    EXPECT_GT(found, 300);
    EXPECT_GT(missed, 300);
}

TEST(Newton, CollapsedCell) {
    // Cell (2,2) has all four corners at one place, so the Jacobian is
    // singular anywhere in it, and so is the edge between its corners and
    // the next cell.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const Grid g = make_grid(5, 5, [](int ix, int iy) {
        if (ix >= 2 && ix <= 3 && iy >= 2 && iy <= 3) {
            return std::pair{150., 150.};
        }
        return std::pair{100. * (ix - 1), 100. * (iy - 1)};
    });
    run_trials(rng, g, "collapsed");
    Trials trials(g);
    for (const float xc : {2.F, 2.5F, 3.F}) {
        for (const float yc : {2.F, 2.7F, 3.F}) {
            for (const int mxitnr : {1, 2, 20}) {
                trials.run(120.F, 260.F, xc, yc, mxitnr, "collapsed cell");
                trials.run(150.F, 150.F, xc, yc, mxitnr, "collapsed cell, at the point");
            }
        }
    }
}

TEST(Newton, LongGridsWithACollapsedCell) {
    // On a grid more than 1000 cells long, the first step from a singular
    // Jacobian, 1000 cells along each axis, ends inside the grid.
    for (const bool along_x : {true, false}) {
        const int mxc = along_x ? 1200 : 3;
        const int myc = along_x ? 3 : 1200;
        const Grid g = make_grid(mxc, myc, [](int ix, int iy) {
            if (ix <= 2 && iy <= 2) {
                return std::pair{5., 5.};
            }
            return std::pair{10. * (ix - 1), 10. * (iy - 1)};
        });
        Trials trials(g);
        for (const auto& [along, across] :
             {std::pair{10050.F, 15.F}, std::pair{12.F, 7.F}, std::pair{4321.F, 3.F}}) {
            const float xp = along_x ? along : across;
            const float yp = along_x ? across : along;
            for (const float xc : {1.F, 1.5F, 2.F}) {
                for (const float yc : {1.F, 1.25F, 2.F}) {
                    for (const int mxitnr : {1, 2, 20}) {
                        trials.run(xp, yp, xc, yc, mxitnr, "long, collapsed cell");
                    }
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
