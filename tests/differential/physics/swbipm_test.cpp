// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBIPM against the reference: the mean peak wave number of the boundary
// points, on rectilinear, curvilinear, other and unstructured grids and in
// one-dimensional mode; windows of one point to some tens, clipped to the
// grid or to a subdomain without its halo; no smoothing when PTRIAD(9) is 0
// or no point is a boundary point; an infinite wave length when every
// boundary point is dry and a NaN one when the mesh size is 0; and the
// return when STPNOW stops. ITEST stays below 80, from which SWBIPM writes.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/swbipm.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swbipm_(float* biphas, const float* dep2, const int* hsibc);

namespace barracuda::swan {
namespace {

constexpr float kDepmin = 0.05F;
constexpr float kTwoPi = 6.2831855F;

struct Case {
    int mxc = 0;
    int myc = 0;
    int mcgrd = 0;
    int msc = 0;
    int mdc = 0;
    std::vector<int> kgrpnt;
    std::vector<float> spcsig;
    std::vector<float> ac2;
    std::vector<float> dep2;
    std::vector<int> hsibc;
    std::vector<float> bphtmp;
};

// The grid, PTRIAD(9), the mesh, the subdomain's edges and LEVERR.
struct Settings {
    int optg = 1;
    bool oned = false;
    float lpar = 0.5F;
    float dx = 10.F;
    float dy = 10.F;
    float cospc = 1.F;
    float sinpc = 0.F;
    float xclen = 100.F;
    float yclen = 100.F;
    int mxcgl = 10;
    int mycgl = 10;
    bool lmxf = true;
    bool lmxl = true;
    bool lmyf = true;
    bool lmyl = true;
    int leverr = 0;
    int maxerr = 1;
};

// How a random case is drawn: the share of grid points in the grid, of
// points that are boundary points, of dry points and of points without
// energy, and the lowest frequency, in rad/s.
struct Shape {
    double wet = 0.8;
    double boundary = 0.3;
    double dry = 0.2;
    double calm = 0.1;
    float sig_low = 0.3F;
};

// A grid of mxc by myc points with a spectrum of 3 to 8 frequencies and
// directions, up to three times stronger in a random frequency. HSIBC holds the bits of REALs, as SWCOMP passes them: wave
// heights in the boundary points, and else zeros of both signs, negative
// values, and now and then a denormal or a NaN, whose bits are positive.
Case random_case(std::mt19937& rng, int mxc, int myc, const Shape& shape) {
    std::uniform_real_distribution<float> fraction(0.F, 1.F);
    std::uniform_real_distribution<float> log_depth(-1.F, 1.5F);
    std::uniform_int_distribution<int> bins(3, 8);
    std::bernoulli_distribution in_grid(shape.wet);
    std::bernoulli_distribution is_boundary(shape.boundary);
    std::bernoulli_distribution is_dry(shape.dry);
    std::bernoulli_distribution is_calm(shape.calm);
    std::bernoulli_distribution rare(0.05);
    std::uniform_int_distribution<int> other(0, 3);

    Case c;
    c.mxc = mxc;
    c.myc = myc;
    c.kgrpnt.resize(static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc));
    int next = 2;
    for (int& k : c.kgrpnt) {
        k = in_grid(rng) ? next++ : 1;
    }
    c.mcgrd = next - 1;

    c.msc = bins(rng);
    c.mdc = bins(rng);
    const float sig1 = shape.sig_low * (1.F + (0.5F * fraction(rng)));
    const float factor = 1.1F + (0.2F * fraction(rng));
    for (int is = 1; is <= c.msc; ++is) {
        c.spcsig.push_back(sig1 * math::pow(factor, static_cast<float>(is - 1)));
    }

    const auto points = static_cast<std::size_t>(c.mcgrd);
    const auto spectrum = static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc);
    c.ac2.resize(spectrum * points);
    std::uniform_int_distribution<std::size_t> peak_bin(0, static_cast<std::size_t>(c.msc) - 1);
    std::uniform_real_distribution<float> boost(1.F, 3.F);
    const auto mdc = static_cast<std::size_t>(c.mdc);
    for (std::size_t i = 0; i < points; ++i) {
        const bool calm = is_calm(rng);
        const std::size_t peak = peak_bin(rng);
        const float peak_level = 0.01F * boost(rng);
        for (std::size_t j = 0; j < spectrum; ++j) {
            const float level = j / mdc == peak ? peak_level : 0.01F;
            c.ac2[(i * spectrum) + j] = calm ? 0.F : level * fraction(rng);
        }
        if (i == 0) {
            c.dep2.push_back(fraction(rng) < 0.5F ? 0.F : 5.F);
        } else if (is_dry(rng)) {
            c.dep2.push_back(kDepmin * fraction(rng));
        } else {
            c.dep2.push_back(math::pow(10.F, log_depth(rng)));
        }
        float height = 0.F;
        if (is_boundary(rng)) {
            height = rare(rng) ? (rare(rng) ? std::numeric_limits<float>::quiet_NaN() : 1.E-40F)
                               : 0.01F + (2.F * fraction(rng));
        } else {
            const std::vector<float> others{0.F, -0.F, -1.F * fraction(rng), -1.E-40F};
            height = others[static_cast<std::size_t>(other(rng))];
        }
        c.hsibc.push_back(std::bit_cast<int>(height));
        const float phase = -1.5707964F * fraction(rng);
        c.bphtmp.push_back(rare(rng) ? -0.F : phase);
    }
    return c;
}

// Runs both sides from the same state and compares BIPHAS, which starts as
// garbage, and the module state.
void compare(const Case& c, const Settings& s) {
    model::Modules m{};
    m.ocpcomm4.printf = 16;
    m.ocpcomm4.leverr = s.leverr;
    m.ocpcomm4.maxerr = s.maxerr;
    m.swcomm2.optg = s.optg;
    m.swcomm3.mxc = c.mxc;
    m.swcomm3.myc = c.myc;
    m.swcomm3.mcgrd = c.mcgrd;
    m.swcomm3.msc = c.msc;
    m.swcomm3.mdc = c.mdc;
    m.swcomm3.grav = 9.81F;
    m.swcomm3.pi2 = kTwoPi;
    m.swcomm3.depmin = kDepmin;
    m.swcomm3.oned = s.oned;
    m.swcomm3.ptriad(9) = s.lpar;
    m.swcomm3.dx = s.dx;
    m.swcomm3.dy = s.dy;
    m.swcomm3.cospc = s.cospc;
    m.swcomm3.sinpc = s.sinpc;
    m.swcomm3.xclen = s.xclen;
    m.swcomm3.yclen = s.yclen;
    m.m_parall.iammaster = true;
    m.m_parall.swint = 1;
    m.m_parall.swreal = 2;
    m.m_parall.swsum = 5;
    m.m_parall.mxcgl = s.mxcgl;
    m.m_parall.mycgl = s.mycgl;
    m.m_parall.lmxf = s.lmxf;
    m.m_parall.lmxl = s.lmxl;
    m.m_parall.lmyf = s.lmyf;
    m.m_parall.lmyl = s.lmyl;
    using fortran::Bounds;
    m.m_genarr.kgrpnt.allocate({Bounds(c.mxc), Bounds(c.myc)});
    std::copy(c.kgrpnt.begin(), c.kgrpnt.end(), m.m_genarr.kgrpnt.data());
    m.m_genarr.spcsig.allocate({Bounds(c.msc)});
    std::copy(c.spcsig.begin(), c.spcsig.end(), m.m_genarr.spcsig.data());
    m.m_genarr.ac2.allocate({Bounds(c.mdc), Bounds(c.msc), Bounds(c.mcgrd)});
    std::copy(c.ac2.begin(), c.ac2.end(), m.m_genarr.ac2.data());
    m.m_snl3.bphtmp.allocate({Bounds(c.mcgrd)});
    std::copy(c.bphtmp.begin(), c.bphtmp.end(), m.m_snl3.bphtmp.data());
    differential::store(m);
    fortran::Io io;

    std::vector<float> biphas_port(static_cast<std::size_t>(c.mcgrd), 7.5F);
    std::vector<float> biphas_ref = biphas_port;
    swbipm(m, io, biphas_port.data(), c.dep2.data(), c.hsibc.data());
    swbipm_(biphas_ref.data(), c.dep2.data(), c.hsibc.data());

    const std::string where = "optg " + std::to_string(s.optg) + (s.oned ? " oned" : "") + " mxc " +
                              std::to_string(c.mxc) + " myc " + std::to_string(c.myc) + " lpar " +
                              std::to_string(s.lpar);
    EXPECT_EQ(differential::mismatches<float>(biphas_port, biphas_ref), "") << "BIPHAS, " << where;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", " << where;
}

// A rotated rectilinear mesh of 5 to 20 metres; now and then a negative
// PTRIAD(9), which gives a window of one point either side.
TEST(Swbipm, Rectilinear) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 15);
    std::uniform_real_distribution<float> mesh(5.F, 20.F);
    std::uniform_real_distribution<float> angle(0.F, kTwoPi);
    std::uniform_real_distribution<float> lpar(0.1F, 1.F);
    std::bernoulli_distribution negative(0.2);
    for (int trial = 0; trial < 30; ++trial) {
        const Case c = random_case(rng, size(rng), size(rng), Shape{});
        Settings s;
        s.dx = mesh(rng);
        s.dy = mesh(rng);
        const float direction = angle(rng);
        s.cospc = std::cos(direction);
        s.sinpc = std::sin(direction);
        s.lpar = negative(rng) ? -lpar(rng) : lpar(rng);
        compare(c, s);
    }
}

// The mean mesh size of a curvilinear grid from the grid's lengths.
TEST(Swbipm, Curvilinear) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 15);
    std::uniform_real_distribution<float> mesh(5.F, 20.F);
    std::uniform_real_distribution<float> lpar(0.1F, 2.F);
    for (int trial = 0; trial < 20; ++trial) {
        const Case c = random_case(rng, size(rng), size(rng), Shape{});
        Settings s;
        s.optg = 3;
        s.mxcgl = c.mxc;
        s.mycgl = c.myc;
        s.xclen = mesh(rng) * static_cast<float>(c.mxc);
        s.yclen = mesh(rng) * static_cast<float>(c.myc);
        s.lpar = lpar(rng);
        compare(c, s);
    }
}

// Any other structured grid takes a mesh size of 1: short waves and a small
// PTRIAD(9) keep the window to some tens of points.
TEST(Swbipm, OtherGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 12);
    std::uniform_real_distribution<float> lpar(0.02F, 0.1F);
    Shape shape;
    shape.sig_low = 1.F;
    for (const int optg : {2, 4}) {
        for (int trial = 0; trial < 8; ++trial) {
            const Case c = random_case(rng, size(rng), size(rng), shape);
            Settings s;
            s.optg = optg;
            s.lpar = lpar(rng);
            compare(c, s);
        }
    }
}

// An unstructured mesh copies BPHTMP whole.
TEST(Swbipm, Unstructured) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 15);
    for (int trial = 0; trial < 6; ++trial) {
        const Case c = random_case(rng, size(rng), size(rng), Shape{});
        Settings s;
        s.optg = 5;
        s.lpar = trial % 2 == 0 ? 0.5F : 0.F;
        compare(c, s);
    }
}

// One-dimensional mode smooths along x only, with the mesh size DX.
TEST(Swbipm, OneDimensional) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> length(1, 40);
    std::uniform_int_distribution<int> rows(1, 3);
    std::uniform_real_distribution<float> mesh(2.F, 20.F);
    std::uniform_real_distribution<float> lpar(0.1F, 1.F);
    for (int trial = 0; trial < 20; ++trial) {
        const Case c = random_case(rng, length(rng), rows(rng), Shape{});
        Settings s;
        s.oned = true;
        s.optg = 1;
        s.dx = mesh(rng);
        s.dy = mesh(rng);
        s.lpar = trial % 5 == 0 ? 0.F : lpar(rng);
        compare(c, s);
    }
}

// No smoothing: PTRIAD(9) is 0, or no point is a boundary point. Each point
// is then its own window, so a biphase of -0 comes back +0.
TEST(Swbipm, NoSmoothing) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 12);
    Shape without_boundary;
    without_boundary.boundary = 0.;
    for (int trial = 0; trial < 12; ++trial) {
        const bool zero = trial % 2 == 0;
        const Case c = random_case(rng, size(rng), size(rng), zero ? Shape{} : without_boundary);
        Settings s;
        s.optg = trial % 3 == 0 ? 3 : 1;
        s.oned = trial % 4 == 3;
        s.lpar = zero ? 0.F : 0.5F;
        compare(c, s);
    }
}

// Every boundary point dry, the dummy point too: the mean wave number is 0,
// the wave length infinite and CEILING past int's range, so the window falls
// back to one point either side.
TEST(Swbipm, DryBoundary) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 12);
    Shape dry;
    dry.dry = 1.;
    for (int trial = 0; trial < 8; ++trial) {
        Case c = random_case(rng, size(rng), size(rng), dry);
        c.dep2[0] = 0.F;
        Settings s;
        s.oned = trial % 4 == 3;
        s.lpar = trial % 2 == 0 ? 0.5F : -0.5F;
        compare(c, s);
    }
}

// A mesh size of 0. Without smoothing the wave length is 0 too, 0/0 is NaN
// and CEILING(NaN) makes the window empty, so BIPHAS is BPHTMP; with it,
// the wave length over 0 is infinite and the window one point either side.
TEST(Swbipm, ZeroMeshSize) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 12);
    for (int trial = 0; trial < 12; ++trial) {
        const Case c = random_case(rng, size(rng), size(rng), Shape{});
        Settings s;
        s.optg = trial % 3 == 1 ? 3 : 1;
        s.oned = trial % 3 == 2;
        s.dx = 0.F;
        s.dy = 0.F;
        s.xclen = 0.F;
        s.yclen = 0.F;
        s.lpar = trial < 6 ? 0.F : 0.5F;
        compare(c, s);
    }
}

// A subdomain of a parallel run: the windows stop at the halo on the sides
// that border another subdomain.
TEST(Swbipm, Subdomain) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(4, 16);
    std::bernoulli_distribution edge(0.5);
    for (int trial = 0; trial < 16; ++trial) {
        const Case c = random_case(rng, size(rng), size(rng), Shape{});
        Settings s;
        s.lmxf = edge(rng);
        s.lmxl = edge(rng);
        s.lmyf = edge(rng);
        s.lmyl = edge(rng);
        compare(c, s);
    }
}

// LEVERR 4 stops SWBIPM after the boundary, before BIPHAS, unless MAXERR is
// -1.
TEST(Swbipm, Stpnow) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> size(1, 12);
    for (int trial = 0; trial < 6; ++trial) {
        const Case c = random_case(rng, size(rng), size(rng), Shape{});
        Settings s;
        s.leverr = 4;
        s.maxerr = trial % 2 == 0 ? 1 : -1;
        compare(c, s);
    }
}

}  // namespace
}  // namespace barracuda::swan
