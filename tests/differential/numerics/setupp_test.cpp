// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SETUPP against the reference, in one-dimensional mode and in two
// dimensions: curvilinear grids with holes and dry points, spectra of a few
// frequencies and directions, the setup shifted to PSETUP(2) in the deepest
// point (LSETUP 1), the first of them on a flat bottom, or left as solved
// (LSETUP 2), and dry points flooded from their neighbours. Dry points keep
// a setup of at most 1.E-7, since SETUPP reports a larger one with MSGERR,
// which writes.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/setupp.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void setupp_(const int* kgrpnt, const int* mstpda, float* setpda, const float* ac2,
                        float* dep2, const float* depsav, float* setup2, const float* xcgrid,
                        const float* ycgrid, const float* spcsig, const float* spcdir);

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
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    std::vector<float> spcsig;
    std::vector<float> spcdir;
    std::vector<float> ac2;
    std::vector<float> dep2;
    std::vector<float> depsav;
    std::vector<float> setup2;
    float ddir = 0.F;
    float frintf = 0.F;
    float cospc = 1.F;
    float sinpc = 0.F;
};

// The run's settings: the mode, LSETUP, PSETUP(2), the number of columns of
// SETPDA, and the iteration limit of SETUP2D in PNUMS(25).
struct Settings {
    bool oned = false;
    int lsetup = 1;
    float psetup2 = 0.F;
    int mstpda = 23;
    float maxit = 200.F;
};

std::size_t at(const Case& c, int ix, int iy) {
    return (static_cast<std::size_t>(iy - 1) * static_cast<std::size_t>(c.mxc)) +
           static_cast<std::size_t>(ix - 1);
}

// Whether some wet grid point is deeper than 0, so that LSETUP 1 has a
// deepest point to shift the setup in.
bool has_deepest_point(const Case& c) {
    for (const int indx : c.kgrpnt) {
        const auto i = static_cast<std::size_t>(indx - 1);
        if (indx > 1 && c.dep2[i] > kDepmin && c.depsav[i] > 0.F) {
            return true;
        }
    }
    return false;
}

// A rotated rectangular grid of mxc by myc points, each moved at random by
// up to a fifth of a mesh, with a spectrum of 3 to 8 frequencies and
// directions. A point is in the grid with probability wet and, if in, dry
// with probability dry. A dry point's depth is at most DEPMIN, its depth
// without setup a little less, and its setup at most 1.E-7; a wet point's
// depth is the depth without setup plus a setup of a few centimetres. The
// dummy point 1 is dry or deep at random, since SETUPP looks at its depth.
Case random_case(std::mt19937& rng, int mxc, int myc, double wet, double dry,
                 float action = 0.01F) {
    std::uniform_real_distribution<float> unit(-1.F, 1.F);
    std::uniform_real_distribution<float> fraction(0.F, 1.F);
    std::uniform_real_distribution<float> angle(0.F, kTwoPi);
    std::uniform_real_distribution<float> log_depth(-1.F, 1.5F);
    std::uniform_int_distribution<int> bins(3, 8);
    std::uniform_int_distribution<int> tiny(0, 4);
    std::bernoulli_distribution in_grid(wet);
    std::bernoulli_distribution is_dry(dry);
    std::bernoulli_distribution at_limit(0.3);
    std::bernoulli_distribution coin(0.5);

    Case c;
    c.mxc = mxc;
    c.myc = myc;
    c.kgrpnt.resize(static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc));
    int next = 2;
    for (int& k : c.kgrpnt) {
        k = in_grid(rng) ? next++ : 1;
    }
    c.mcgrd = next - 1;

    const float theta = angle(rng);
    const float dx = 10.F * (1.5F + unit(rng));
    const float dy = 10.F * (1.5F + unit(rng));
    c.xcgrid.resize(c.kgrpnt.size());
    c.ycgrid.resize(c.kgrpnt.size());
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const float x = (static_cast<float>(ix - 1) * dx) + (0.2F * dx * unit(rng));
            const float y = (static_cast<float>(iy - 1) * dy) + (0.2F * dy * unit(rng));
            c.xcgrid[at(c, ix, iy)] = (std::cos(theta) * x) - (std::sin(theta) * y) + 1000.F;
            c.ycgrid[at(c, ix, iy)] = (std::sin(theta) * x) + (std::cos(theta) * y) - 500.F;
        }
    }

    c.msc = bins(rng);
    c.mdc = bins(rng);
    const float sig1 = 0.3F + (0.2F * fraction(rng));
    const float factor = 1.1F + (0.2F * fraction(rng));
    for (int is = 1; is <= c.msc; ++is) {
        c.spcsig.push_back(sig1 * std::pow(factor, static_cast<float>(is - 1)));
    }
    c.frintf = std::log(factor);
    c.ddir = kTwoPi / static_cast<float>(c.mdc);
    const float theta0 = angle(rng);
    std::vector<float> theta_d;
    for (int id = 1; id <= c.mdc; ++id) {
        theta_d.push_back(theta0 + (static_cast<float>(id - 1) * c.ddir));
    }
    const std::vector<float (*)(float)> columns{[](float t) { return t; },
                                                [](float t) { return std::cos(t); },
                                                [](float t) { return std::sin(t); },
                                                [](float t) { return std::cos(t) * std::cos(t); },
                                                [](float t) { return std::cos(t) * std::sin(t); },
                                                [](float t) { return std::sin(t) * std::sin(t); }};
    for (const auto& column : columns) {
        for (const float t : theta_d) {
            c.spcdir.push_back(column(t));
        }
    }
    const float direction = angle(rng);
    c.cospc = std::cos(direction);
    c.sinpc = std::sin(direction);

    const auto points = static_cast<std::size_t>(c.mcgrd);
    c.ac2.resize(static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc) * points);
    for (float& a : c.ac2) {
        a = action * fraction(rng);
    }
    for (std::size_t i = 0; i < points; ++i) {
        if (i == 0) {
            c.dep2.push_back(coin(rng) ? 0.F : 5.F);
            c.depsav.push_back(c.dep2.back());
            c.setup2.push_back(0.1F * unit(rng));
        } else if (is_dry(rng)) {
            c.dep2.push_back(at_limit(rng) ? kDepmin : kDepmin * fraction(rng));
            c.depsav.push_back(c.dep2.back() - (0.05F * fraction(rng)));
            c.setup2.push_back(0.5E-7F * static_cast<float>(tiny(rng) - 2));
        } else {
            c.depsav.push_back(math::pow(10.F, log_depth(rng)));
            c.setup2.push_back(0.04F * unit(rng));
            c.dep2.push_back(c.depsav.back() + c.setup2.back());
        }
    }
    return c;
}

// A random case with a deepest point, which LSETUP 1 needs.
Case random_case_with_deepest_point(std::mt19937& rng, int mxc, int myc, double wet, double dry,
                                    float action = 0.01F) {
    Case c = random_case(rng, mxc, myc, wet, dry, action);
    while (!has_deepest_point(c)) {
        c = random_case(rng, mxc, myc, wet, dry, action);
    }
    return c;
}

// Runs both sides from the same state and compares SETPDA, DEP2 and SETUP2,
// and the module state. SETPDA starts as garbage, which SETUPP clears.
void compare(const Case& c, const Settings& s) {
    model::Modules m{};
    m.ocpcomm4.printf = 16;
    m.swcomm3.mxc = c.mxc;
    m.swcomm3.myc = c.myc;
    m.swcomm3.mcgrd = c.mcgrd;
    m.swcomm3.msc = c.msc;
    m.swcomm3.mdc = c.mdc;
    m.swcomm3.ddir = c.ddir;
    m.swcomm3.frintf = c.frintf;
    m.swcomm3.cospc = c.cospc;
    m.swcomm3.sinpc = c.sinpc;
    m.swcomm3.grav = 9.81F;
    m.swcomm3.depmin = kDepmin;
    m.swcomm3.oned = s.oned;
    m.swcomm3.lsetup = s.lsetup;
    m.swcomm3.psetup(2) = s.psetup2;
    m.swcomm3.pnums(23) = 1.E-5F;
    m.swcomm3.pnums(24) = 0.F;
    m.swcomm3.pnums(25) = s.maxit;
    differential::store(m);
    fortran::Io io;

    std::vector<float> setpda_port(
        static_cast<std::size_t>(c.mcgrd) * static_cast<std::size_t>(s.mstpda), 7.5F);
    std::vector<float> setpda_ref = setpda_port;
    std::vector<float> dep2_port = c.dep2;
    std::vector<float> dep2_ref = c.dep2;
    std::vector<float> setup2_port = c.setup2;
    std::vector<float> setup2_ref = c.setup2;
    setupp(m, io, c.kgrpnt.data(), s.mstpda, setpda_port.data(), c.ac2.data(), dep2_port.data(),
           c.depsav.data(), setup2_port.data(), c.xcgrid.data(), c.ycgrid.data(), c.spcsig.data(),
           c.spcdir.data());
    setupp_(c.kgrpnt.data(), &s.mstpda, setpda_ref.data(), c.ac2.data(), dep2_ref.data(),
            c.depsav.data(), setup2_ref.data(), c.xcgrid.data(), c.ycgrid.data(), c.spcsig.data(),
            c.spcdir.data());

    const std::string where = std::string(s.oned ? "oned" : "2d") + " mxc " +
                              std::to_string(c.mxc) + " myc " + std::to_string(c.myc) + " mcgrd " +
                              std::to_string(c.mcgrd) + " lsetup " + std::to_string(s.lsetup) +
                              " psetup2 " + std::to_string(s.psetup2);
    EXPECT_EQ(differential::mismatches<float>(setpda_port, setpda_ref), "") << "SETPDA, " << where;
    EXPECT_EQ(differential::mismatches<float>(dep2_port, dep2_ref), "") << "DEP2, " << where;
    EXPECT_EQ(differential::mismatches<float>(setup2_port, setup2_ref), "") << "SETUP2, " << where;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", " << where;
}

// Each grid line integrated from its first point, along rows of 1 to 30
// points, in one row or several.
TEST(Setupp, OneDimensional) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int mstpda = 23;
    for (const int mxc : {1, 2, 3, 9, 30}) {
        for (const int myc : {1, 2}) {
            for (const double wet : {1.0, 0.8}) {
                for (const double dry : {0.0, 0.3}) {
                    for (const int lsetup : {1, 2}) {
                        const Case c = random_case_with_deepest_point(rng, mxc, myc, wet, dry);
                        mstpda = mstpda == 23 ? 24 : 23;
                        compare(
                            c,
                            {.oned = true, .lsetup = lsetup, .psetup2 = 0.02F, .mstpda = mstpda});
                    }
                }
            }
        }
    }
}

TEST(Setupp, TwoDimensional) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int mstpda = 23;
    for (int mxc = 2; mxc <= 5; ++mxc) {
        for (int myc = 2; myc <= 5; ++myc) {
            for (const double wet : {1.0, 0.75}) {
                for (const double dry : {0.0, 0.3}) {
                    for (const int lsetup : {1, 2}) {
                        const Case c = random_case_with_deepest_point(rng, mxc, myc, wet, dry);
                        mstpda = mstpda == 23 ? 24 : 23;
                        compare(c, {.lsetup = lsetup, .psetup2 = -0.01F, .mstpda = mstpda});
                    }
                }
            }
        }
    }
}

TEST(Setupp, LargerGrids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const auto& [mxc, myc] : {std::pair{12, 9}, std::pair{9, 14}, std::pair{20, 16}}) {
        for (const double wet : {1.0, 0.85}) {
            for (const int lsetup : {1, 2}) {
                const Case c = random_case_with_deepest_point(rng, mxc, myc, wet, 0.25);
                compare(c, {.lsetup = lsetup, .maxit = 2000.F});
            }
        }
    }
}

// A setup well above or below the depth of the dry points, from PSETUP(2)
// or from strong waves, floods dry points from their wet neighbours or
// dries wet ones.
TEST(Setupp, Flooding) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const bool oned : {true, false}) {
        for (const float psetup2 : {-0.2F, 0.F, 0.03F, 0.4F}) {
            for (const float action : {0.01F, 1.F}) {
                const Case c =
                    random_case_with_deepest_point(rng, 7, oned ? 1 : 6, 0.9, 0.4, action);
                compare(c, {.oned = oned, .lsetup = 1, .psetup2 = psetup2});
                compare(c, {.oned = oned, .lsetup = 2});
            }
        }
    }
}

// On a flat bottom every wet point is as deep as the deepest without setup,
// and LSETUP 1 shifts the setup in the first of them, whatever their depths
// with setup.
TEST(Setupp, FlatBottom) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const bool oned : {true, false}) {
        for (int trial = 0; trial < 3; ++trial) {
            Case c = random_case_with_deepest_point(rng, 7, oned ? 1 : 6, 0.9, 0.2);
            for (std::size_t i = 1; i < c.dep2.size(); ++i) {
                if (c.dep2[i] > kDepmin) {
                    c.depsav[i] = 2.F;
                    c.dep2[i] = c.depsav[i] + c.setup2[i];
                }
            }
            compare(c, {.oned = oned, .lsetup = 1, .psetup2 = 0.05F});
        }
    }
}

// Without iterations SETUP2D leaves the setup of the dry points as it was,
// up to 1.E-7 in size, which SETUPP accepts without a message.
TEST(Setupp, DrySetupAtTheLimit) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const float maxit : {0.F, 1.F}) {
        Case c = random_case_with_deepest_point(rng, 6, 5, 1.0, 0.4);
        for (std::size_t i = 1; i < c.setup2.size(); ++i) {
            if (c.dep2[i] <= kDepmin) {
                c.setup2[i] = (i % 2) == 0 ? 1.E-7F : -1.E-7F;
            }
        }
        compare(c, {.lsetup = 1, .psetup2 = 0.1F, .maxit = maxit});
    }
}

}  // namespace
}  // namespace barracuda::swan
