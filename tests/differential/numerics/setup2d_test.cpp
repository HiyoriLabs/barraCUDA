// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SETUP2D against the reference: curvilinear grids from 2 by 2 points up,
// with holes and dry points, under Neumann and Dirichlet (nested)
// boundaries; cells whose Jacobian vanishes; solvers that converge, run out
// of iterations or diverge; and the three estimates of the relaxation
// factor by grid size. The output options stay off, since they write.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/setup2d.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void setup2d_(float* setup, const float* xcgrid, const float* ycgrid, const float* wfrcx,
                         const float* wfrcy, const int* kgrpnt, const float* depth, float* amat,
                         float* rhs, float* jcta);

namespace barracuda::swan {
namespace {

constexpr float kDepmin = 0.05F;

struct Grid {
    int mxc = 0;
    int myc = 0;
    int mcgrd = 0;
    std::vector<int> kgrpnt;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    std::vector<float> depth;
    std::vector<float> wfrcx;
    std::vector<float> wfrcy;
    std::vector<float> setup;
};

// The solver's settings in PNUMS(23:25), and LSETUP.
struct Solver {
    float reps = 1.E-5F;
    float iamout = 0.F;
    float maxit = 300.F;
    int lsetup = 1;
};

std::size_t at(const Grid& g, int ix, int iy) {
    return (static_cast<std::size_t>(iy - 1) * static_cast<std::size_t>(g.mxc)) +
           static_cast<std::size_t>(ix - 1);
}

// A rotated rectangular grid of mxc by myc points, each point moved at
// random by up to a fifth of a mesh. A point is in the grid with
// probability wet and, if in, dry (its depth at most DEPMIN) with
// probability dry. Points outside the grid are 1 in KGRPNT; MCGRD counts
// the grid points, the dummy point 1 and padding unused points. The wave
// forces are of the order of force.
Grid random_grid(std::mt19937& rng, int mxc, int myc, double wet, double dry, int padding = 0,
                 float force = 1.F) {
    std::uniform_real_distribution<float> unit(-1.F, 1.F);
    std::uniform_real_distribution<float> fraction(0.F, 1.F);
    std::uniform_real_distribution<float> angle(0.F, 6.2831855F);
    std::uniform_real_distribution<float> log_depth(-1.F, 2.F);
    std::bernoulli_distribution in_grid(wet);
    std::bernoulli_distribution is_dry(dry);
    std::bernoulli_distribution at_limit(0.3);

    Grid g;
    g.mxc = mxc;
    g.myc = myc;
    g.kgrpnt.resize(static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc));
    int next = 2;
    for (int& k : g.kgrpnt) {
        k = in_grid(rng) ? next++ : 1;
    }
    g.mcgrd = next - 1 + padding;

    const float theta = angle(rng);
    const float dx = 10.F * (1.5F + unit(rng));
    const float dy = 10.F * (1.5F + unit(rng));
    g.xcgrid.resize(g.kgrpnt.size());
    g.ycgrid.resize(g.kgrpnt.size());
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const float x = (static_cast<float>(ix - 1) * dx) + (0.2F * dx * unit(rng));
            const float y = (static_cast<float>(iy - 1) * dy) + (0.2F * dy * unit(rng));
            g.xcgrid[at(g, ix, iy)] = (std::cos(theta) * x) - (std::sin(theta) * y) + 1000.F;
            g.ycgrid[at(g, ix, iy)] = (std::sin(theta) * x) + (std::cos(theta) * y) - 500.F;
        }
    }

    const auto size = static_cast<std::size_t>(g.mcgrd);
    for (std::size_t i = 0; i < size; ++i) {
        if (is_dry(rng)) {
            g.depth.push_back(at_limit(rng) ? kDepmin : kDepmin * fraction(rng));
        } else {
            g.depth.push_back(math::pow(10.F, log_depth(rng)));
        }
        g.wfrcx.push_back(force * unit(rng));
        g.wfrcy.push_back(force * unit(rng));
        g.setup.push_back(0.1F * unit(rng));
    }
    return g;
}

// Runs both sides from the same state and compares every output, the work
// arrays included, and CSETUP. Returns CSETUP, whether the solver converged.
bool compare(const Grid& g, const Solver& s, bool csetup_before = false) {
    model::Modules m{};
    m.ocpcomm4.printf = 16;
    m.swcomm3.mxc = g.mxc;
    m.swcomm3.myc = g.myc;
    m.swcomm3.mcgrd = g.mcgrd;
    m.swcomm3.depmin = kDepmin;
    m.swcomm3.lsetup = s.lsetup;
    m.swcomm3.pnums(23) = s.reps;
    m.swcomm3.pnums(24) = s.iamout;
    m.swcomm3.pnums(25) = s.maxit;
    m.swcomm3.csetup = csetup_before;
    differential::store(m);
    fortran::Io io;

    const auto size = static_cast<std::size_t>(g.mcgrd);
    std::vector<float> setup_port = g.setup;
    std::vector<float> setup_ref = g.setup;
    std::vector<float> amat_port(size * 9, 7.5F);
    std::vector<float> amat_ref = amat_port;
    std::vector<float> rhs_port(size, -3.25F);
    std::vector<float> rhs_ref = rhs_port;
    std::vector<float> jcta_port(size * 8, 1.E30F);
    std::vector<float> jcta_ref = jcta_port;
    setup2d(m, io, setup_port.data(), g.xcgrid.data(), g.ycgrid.data(), g.wfrcx.data(),
            g.wfrcy.data(), g.kgrpnt.data(), g.depth.data(), amat_port.data(), rhs_port.data(),
            jcta_port.data());
    setup2d_(setup_ref.data(), g.xcgrid.data(), g.ycgrid.data(), g.wfrcx.data(), g.wfrcy.data(),
             g.kgrpnt.data(), g.depth.data(), amat_ref.data(), rhs_ref.data(), jcta_ref.data());

    const std::string where = "mxc " + std::to_string(g.mxc) + " myc " + std::to_string(g.myc) +
                              " mcgrd " + std::to_string(g.mcgrd) + " lsetup " +
                              std::to_string(s.lsetup);
    EXPECT_EQ(differential::mismatches<float>(jcta_port, jcta_ref), "") << "JCTA, " << where;
    EXPECT_EQ(differential::mismatches<float>(rhs_port, rhs_ref), "") << "RHS, " << where;
    EXPECT_EQ(differential::mismatches<float>(amat_port, amat_ref), "") << "AMAT, " << where;
    EXPECT_EQ(differential::mismatches<float>(setup_port, setup_ref), "") << "SETUP, " << where;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", " << where;
    return m.swcomm3.csetup;
}

TEST(Setup2d, SmallGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    bool csetup_before = false;
    for (int mxc = 2; mxc <= 5; ++mxc) {
        for (int myc = 2; myc <= 5; ++myc) {
            for (const double wet : {1.0, 0.7}) {
                for (const double dry : {0.0, 0.25}) {
                    for (const int lsetup : {1, 2}) {
                        const Grid g = random_grid(rng, mxc, myc, wet, dry);
                        csetup_before = !csetup_before;
                        compare(g, {.lsetup = lsetup}, csetup_before);
                    }
                }
            }
        }
    }
}

TEST(Setup2d, LargerGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const auto& [mxc, myc] : {std::pair{12, 9}, std::pair{9, 14}, std::pair{21, 17}}) {
        for (const double wet : {1.0, 0.85}) {
            for (const int lsetup : {1, 2}) {
                const Grid g = random_grid(rng, mxc, myc, wet, 0.1);
                compare(g, {.reps = 1.E-6F, .maxit = 3000.F, .lsetup = lsetup});
            }
        }
    }
}

// Row 2 of the grid on row 1, column 2 on column 1, or both: the cells
// between them have no area, so their Jacobians vanish and so may the
// diagonal of the matrix in wet points.
TEST(Setup2d, CollapsedCells) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const int collapse : {1, 2, 3}) {
        for (const int lsetup : {1, 2}) {
            Grid g = random_grid(rng, 5, 4, 1.0, 0.0);
            for (int iy = 1; iy <= g.myc; ++iy) {
                for (int ix = 1; ix <= g.mxc; ++ix) {
                    const bool row = (collapse & 1) != 0 && iy == 2;
                    const bool column = (collapse & 2) != 0 && ix == 2;
                    const int from_x = column ? 1 : ix;
                    const int from_y = row ? 1 : iy;
                    g.xcgrid[at(g, ix, iy)] = g.xcgrid[at(g, from_x, from_y)];
                    g.ycgrid[at(g, ix, iy)] = g.ycgrid[at(g, from_x, from_y)];
                }
            }
            compare(g, {.maxit = 50.F, .lsetup = lsetup});
        }
    }
}

// MAXIT is INT(PNUMS(25)) and IAMOUT INT(PNUMS(24)); neither rounds, so
// IAMOUT stays 0 and no message is written.
TEST(Setup2d, IterationLimit) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const float maxit : {0.F, 0.99F, 1.F, 2.7F, 6.F}) {
        for (const int lsetup : {1, 2}) {
            const Grid g = random_grid(rng, 7, 6, 0.9, 0.1);
            EXPECT_FALSE(compare(
                g, {.reps = 1.E-6F, .iamout = 0.99F, .maxit = maxit, .lsetup = lsetup}, true))
                << "maxit " << maxit;
        }
    }
}

// A residual above 1E8 stops the solver and zeroes the whole of SETUP.
TEST(Setup2d, Divergence) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const float force : {1.E10F, 1.E14F}) {
        for (const int lsetup : {1, 2}) {
            const Grid g = random_grid(rng, 6, 5, 0.9, 0.1, 3, force);
            EXPECT_FALSE(compare(g, {.lsetup = lsetup}, true)) << "force " << force;
        }
    }
}

// The relaxation factor comes from MCGRD: below 100, below 1000 and above.
TEST(Setup2d, RelaxationByGridSize) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const int mcgrd : {99, 100, 999, 1000, 4000}) {
        for (const int lsetup : {1, 2}) {
            // 56 grid points and the dummy point 1, then padding.
            const Grid g = random_grid(rng, 8, 7, 1.0, 0.0, mcgrd - 57);
            ASSERT_EQ(g.mcgrd, mcgrd);
            compare(g, {.reps = 1.E-6F, .maxit = 2000.F, .lsetup = lsetup});
        }
    }
}

// With the Dirichlet condition of a nested run the system is regular and
// the solver converges, so IAMOUT 1 writes nothing.
TEST(Setup2d, ConvergesSilently) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const auto& [mxc, myc] : {std::pair{3, 3}, std::pair{6, 5}, std::pair{10, 12}}) {
        const Grid g = random_grid(rng, mxc, myc, 1.0, 0.0);
        EXPECT_TRUE(compare(g, {.reps = 1.E-4F, .iamout = 1.F, .maxit = 10000.F, .lsetup = 2}))
            << "mxc " << mxc << " myc " << myc;
    }
}

}  // namespace
}  // namespace barracuda::swan
