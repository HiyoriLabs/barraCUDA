// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// TCROSS against the reference: links and obstacle sides at random at
// several scales, including scales where the products in TCROSS approach the
// smallest normal number and where they overflow; exhaustively on two small
// lattices, where links and sides touch, overlap, are parallel, vertical or
// of zero length; on realistic projected and spherical grids, where obstacle
// corners sit on grid points and sides run along grid lines; for links only
// a few subnormal or normal units wide; and with infinite and NaN
// coordinates. The result and X1ONOBST are compared, X1ONOBST from either
// initial value, since TCROSS sets it only for a crossing.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <ios>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/tcross.hpp"
#include "support/modules_bridge.hpp"

extern "C" int tcross_(const float* x1, const float* x2, const float* x3, const float* x4,
                       const float* y1, const float* y2, const float* y3, const float* y4,
                       int* x1onobst);

namespace barracuda::swan {
namespace {

// The link from grid point 1 to grid point 2 and the obstacle side from
// corner 3 to corner 4.
struct Segments {
    float x1;
    float y1;
    float x2;
    float y2;
    float x3;
    float y3;
    float x4;
    float y4;
};

class Tcross : public ::testing::Test {
protected:
    void SetUp() override { differential::store(m_); }

    // Compares the port with the reference for one case and both initial
    // values of X1ONOBST.
    void check(const Segments& s) {
        ++cases_;
        for (const bool initial : {false, true}) {
            bool onobst = initial;
            int onobst_ref = initial ? 1 : 0;
            const bool crossed =
                tcross(m_, io_, s.x1, s.x2, s.x3, s.x4, s.y1, s.y2, s.y3, s.y4, onobst);
            const int crossed_ref =
                tcross_(&s.x1, &s.x2, &s.x3, &s.x4, &s.y1, &s.y2, &s.y3, &s.y4, &onobst_ref);
            if (crossed_ref != (crossed ? 1 : 0) || onobst_ref != (onobst ? 1 : 0)) {
                if (++mismatches_ <= 5) {
                    std::ostringstream text;
                    text << std::hexfloat << "P1(" << s.x1 << "," << s.y1 << ") P2(" << s.x2 << ","
                         << s.y2 << ") P3(" << s.x3 << "," << s.y3 << ") P4(" << s.x4 << "," << s.y4
                         << ") X1ONOBST from " << initial << ": port " << crossed << "/" << onobst
                         << ", reference " << crossed_ref << "/" << onobst_ref;
                    ADD_FAILURE() << text.str();
                }
            }
            if (!initial && crossed_ref != 0) {
                ++crossings_;
                on_obstacle_ += onobst_ref != 0 ? 1 : 0;
            }
        }
    }

    void TearDown() override {
        EXPECT_EQ(mismatches_, 0) << "of " << cases_ << " cases";
        model::Modules after{};
        differential::load(after);
        const auto state = differential::differences(m_, after);
        EXPECT_TRUE(state.empty()) << "module state: " << (state.empty() ? "" : state.front());
    }

    model::Modules m_{};
    fortran::Io io_;
    int cases_ = 0;
    int mismatches_ = 0;
    int crossings_ = 0;
    int on_obstacle_ = 0;
};

// Random segments with coordinates in [-scale, scale].
void random_segments(std::mt19937& rng, float scale, int count, const auto& check) {
    std::uniform_real_distribution<float> coordinate(-scale, scale);
    for (int n = 0; n < count; ++n) {
        Segments s{};
        for (float* x : {&s.x1, &s.y1, &s.x2, &s.y2, &s.x3, &s.y3, &s.x4, &s.y4}) {
            *x = coordinate(rng);
        }
        check(s);
    }
}

TEST_F(Tcross, RandomSegments) {
    std::mt19937 rng(2553);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto run = [this](const Segments& s) { check(s); };
    random_segments(rng, 10.F, 20000, run);
    random_segments(rng, 1.E-3F, 5000, run);
    EXPECT_GT(crossings_, 1000);
}

// Coordinates near 2**-63, where A*E and D*B are near TINY, and near 2**63,
// where they overflow and DIV1 becomes infinite or NaN.
TEST_F(Tcross, ExtremeScales) {
    std::mt19937 rng(2554);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto run = [this](const Segments& s) { check(s); };
    random_segments(rng, std::ldexp(1.F, -62), 20000, run);
    random_segments(rng, std::ldexp(1.F, -64), 20000, run);
    random_segments(rng, std::ldexp(1.F, 63), 20000, run);
    EXPECT_GT(crossings_, 1000);
}

// Every case with coordinates from a lattice of four values: links and sides
// that cross at their ends, overlap, are parallel or collinear, vertical, or
// of zero length.
TEST_F(Tcross, Lattice) {
    for (const std::array<float, 4> lattice :
         {std::array<float, 4>{0.F, 1.F, 2.F, 3.F}, std::array<float, 4>{0.F, 0.1F, 0.2F, 0.3F}}) {
        for (int code = 0; code < 1 << 16; ++code) {
            const auto value = [&lattice, code](int k) {
                return lattice.at(static_cast<std::size_t>((code >> (2 * k)) & 3));
            };
            check({value(0), value(1), value(2), value(3), value(4), value(5), value(6), value(7)});
        }
    }
    EXPECT_GT(on_obstacle_, 1000);
    EXPECT_GT(crossings_ - on_obstacle_, 1000);
}

// The links of a grid of nx by ny points against obstacle sides with corners
// at random, at grid points, along grid lines, and through grid points.
void grid_cases(std::mt19937& rng, double x0, double y0, double dx, double dy, double alpha,
                const auto& check) {
    constexpr int nx = 12;
    constexpr int ny = 9;
    const auto x = [&](double i, double j) {
        return static_cast<float>(x0 + std::cos(alpha) * i * dx - std::sin(alpha) * j * dy);
    };
    const auto y = [&](double i, double j) {
        return static_cast<float>(y0 + std::sin(alpha) * i * dx + std::cos(alpha) * j * dy);
    };
    std::uniform_real_distribution<double> along_x(-1., nx);
    std::uniform_real_distribution<double> along_y(-1., ny);
    std::uniform_int_distribution<int> point_x(0, nx - 1);
    std::uniform_int_distribution<int> point_y(0, ny - 1);
    std::vector<std::array<float, 4>> sides;
    for (int n = 0; n < 12; ++n) {
        const double i3 = along_x(rng);
        const double j3 = along_y(rng);
        const double i4 = along_x(rng);
        const double j4 = along_y(rng);
        sides.push_back({x(i3, j3), y(i3, j3), x(i4, j4), y(i4, j4)});
        const int k3 = point_x(rng);
        const int l3 = point_y(rng);
        const int k4 = point_x(rng);
        const int l4 = point_y(rng);
        sides.push_back({x(k3, l3), y(k3, l3), x(k4, l4), y(k4, l4)});
        sides.push_back({x(k3, l3), y(k3, l3), x(i4, j4), y(i4, j4)});
        sides.push_back({x(i3, l3), y(i3, l3), x(i4, l3), y(i4, l3)});
        sides.push_back({x(k3, j3), y(k3, j3), x(k3, j4), y(k3, j4)});
        sides.push_back(
            {x(2. * k3 - i4, 2. * l3 - j4), y(2. * k3 - i4, 2. * l3 - j4), x(i4, j4), y(i4, j4)});
    }
    for (const auto& side : sides) {
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                if (i > 0) {
                    check({x(i, j), y(i, j), x(i - 1, j), y(i - 1, j), side[0], side[1], side[2],
                           side[3]});
                }
                if (j > 0) {
                    check({x(i, j), y(i, j), x(i, j - 1), y(i, j - 1), side[0], side[1], side[2],
                           side[3]});
                }
            }
        }
    }
}

TEST_F(Tcross, ProjectedGrids) {
    std::mt19937 rng(2555);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto run = [this](const Segments& s) { check(s); };
    grid_cases(rng, 0., 0., 100., 100., 0., run);
    grid_cases(rng, 1250., -730., 50., 75., 0., run);
    grid_cases(rng, 35000., 12000., 250., 200., 0.5, run);
    grid_cases(rng, -800., 400., 20., 15., -1.2, run);
    EXPECT_GT(on_obstacle_, 50);
    EXPECT_GT(crossings_ - on_obstacle_, 1000);
}

TEST_F(Tcross, SphericalGrids) {
    std::mt19937 rng(2556);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto run = [this](const Segments& s) { check(s); };
    grid_cases(rng, 3.25, 51.5, 0.01, 0.0075, 0., run);
    grid_cases(rng, -71.4, -33.1, 0.0003, 0.0002, 0., run);
    grid_cases(rng, 140.2, 35.6, 0.05, 0.04, 0.3, run);
    EXPECT_GT(on_obstacle_, 50);
    EXPECT_GT(crossings_ - on_obstacle_, 1000);
}

// A link from (x, y) to (x + dx, y + 1) across sides through or near its
// ends, for dx from zero through subnormal and tiny to EPS-sized widths,
// where TCROSS swaps the roles of link and side and judges X1ONOBST by MIU;
// and nearly vertical links along nearly vertical sides.
TEST_F(Tcross, NarrowLinks) {
    constexpr float tiny = std::numeric_limits<float>::min();
    constexpr float eps = std::numeric_limits<float>::epsilon();
    const float widths[] = {0.F,        std::numeric_limits<float>::denorm_min(),
                            tiny / 2.F, tiny,
                            2.F * tiny, 1.E-30F,
                            1.E-10F,    eps / 4.F,
                            eps / 2.F,  eps,
                            2.F * eps,  1.E-6F};
    const float heights[] = {0.F, tiny, 1.E-20F, 1.F};
    const float levels[] = {-0.25F, 0.F, eps / 2.F, eps, 0.5F, 1.F - eps, 1.F, 1.25F};
    for (const float x : {0.F, 3.5F}) {
        for (const float width : widths) {
            for (const float sign : {1.F, -1.F}) {
                for (const float height : heights) {
                    for (const float level : levels) {
                        const float x2 = x + sign * width;
                        const float y3 = level * height;
                        check({x, 0.F, x2, height, x - 1.F, y3, x + 1.F, y3});
                        check({x, 0.F, x2, height, x + 1.F, y3, x - 1.F, -y3});
                        check({x, 0.F, x2, height, x, y3, x + 2.F, y3 + 1.F});
                        check({x2, height, x, 0.F, x - 1.F, y3, x + 1.F, y3});
                        check({x, 0.F, x2, height, x + width / 2.F, -1.F, x + width / 2.F, 1.F});
                    }
                }
            }
        }
    }
    // Links and sides both vertical to within subnormal widths, where the
    // side's own width decides whether TCROSS can solve for the crossing.
    const float slivers[] = {0.F, std::numeric_limits<float>::denorm_min(), tiny / 2.F, tiny};
    const float ends[] = {-1.F, 1.F, 3.F, 5.F};
    for (const float width : slivers) {
        for (const float tilt : slivers) {
            for (const float shift : {0.F, -tiny / 4.F, tiny / 4.F}) {
                for (const float y3 : ends) {
                    for (const float y4 : ends) {
                        check({0.F, 0.F, width, 4.F, shift, y3, shift + tilt, y4});
                        check({0.F, 0.F, -width, 4.F, shift, y3, shift - tilt, y4});
                    }
                }
            }
        }
    }
    EXPECT_GT(on_obstacle_, 10);
    EXPECT_GT(crossings_ - on_obstacle_, 10);
}

// Crossing and non-crossing cases with one coordinate infinite or NaN.
TEST_F(Tcross, NonFinite) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Segments bases[] = {
        {0.F, 0.F, 1.F, 0.F, 0.5F, -1.F, 0.5F, 1.F}, {0.F, 0.F, 0.F, 1.F, -1.F, 0.5F, 1.F, 0.5F},
        {0.F, 0.F, 1.F, 1.F, 0.F, 1.F, 1.F, 0.F},    {0.F, 0.F, 1.F, 0.F, 0.F, -1.F, 0.F, 1.F},
        {0.F, 0.F, 1.F, 0.F, 2.F, -1.F, 2.F, 1.F},
    };
    for (const Segments& base : bases) {
        check(base);
        for (int k = 0; k < 8; ++k) {
            for (const float value : {nan, inf, -inf}) {
                Segments s = base;
                std::array<float*, 8> fields{&s.x1, &s.y1, &s.x2, &s.y2,
                                             &s.x3, &s.y3, &s.x4, &s.y4};
                *fields.at(static_cast<std::size_t>(k)) = value;
                check(s);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
