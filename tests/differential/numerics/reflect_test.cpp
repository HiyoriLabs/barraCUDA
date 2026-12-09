// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// REFLECT against the reference, on full-circle and sector spectral grids
// of many sizes, for obstacle sides at many orientations on either side of
// the grid point and in line with it, with specular reflection and with
// scattering filters that are cut at several widths or not at all, with a
// constant reflection coefficient and with one that varies with frequency
// and is clipped at 0 and 1, and with transmission coefficients that make
// reflection and transmission exceed one. Sweeps switch some bins on, all
// or none. The test compares REFLSO, REF0, REFLTST from both initial values
// and the module state.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/reflect.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void reflect_(const float* ac2, float* reflso, const float* x1, const float* y1,
                         const float* x2, const float* y2, const float* x3, const float* y3,
                         const float* x4, const float* y4, const float* cax, const float* cay,
                         const float* rdx, const float* rdy, const int* ilink, float* ref0,
                         const int* lrefdiff, const float* pown, const int* anybin,
                         const int* lrfrd, const float* spcsig, const float* spcdir,
                         const float* fd1, const float* fd2, const float* fd3, const float* fd4,
                         const float* obredf, int* refltst);

namespace barracuda::swan {
namespace {

constexpr int micmax = model::Swcomm3::micmax;
constexpr int mcgrd = 6;
constexpr std::size_t maxbins = 1024;

// Grid point 1, its neighbour 2 across the link, and the obstacle side
// from corner 3 to corner 4.
struct Geometry {
    float x1, y1, x2, y2, x3, y3, x4, y4;
};

// A side of length len at angle theta through the middle of link ilink
// from (x1,y1), shifted along itself by shift times its length.
Geometry crossing(int ilink, double x1, double y1, double h, double theta, double len,
                  double shift = 0.) {
    const double x2 = ilink == 1 ? x1 - h : x1;
    const double y2 = ilink == 1 ? y1 : y1 - h;
    const double xm = (0.5 * (x1 + x2)) + (shift * len * std::cos(theta));
    const double ym = (0.5 * (y1 + y2)) + (shift * len * std::sin(theta));
    const double ex = 0.5 * len * std::cos(theta);
    const double ey = 0.5 * len * std::sin(theta);
    return {static_cast<float>(x1),      static_cast<float>(y1),      static_cast<float>(x2),
            static_cast<float>(y2),      static_cast<float>(xm - ex), static_cast<float>(ym - ey),
            static_cast<float>(xm + ex), static_cast<float>(ym + ey)};
}

struct Options {
    int ilink = 1;
    float ref0 = 0.6F;
    int lrefdiff = 0;
    float pown = 1.F;
    int lrfrd = 0;
    std::array<float, 4> fd{0.5F, 0.8F, 2.F, 1.2F};
    // OBREDF of link ilink is drawn from [0, obredf); that of the other
    // link is one, so that reading it would make REFLTST false.
    float obredf = 0.3F;
};

struct Outcome {
    std::string mismatches;
    bool reflected = false;
    bool exceeded = false;
};

// The spectral grid and the fields at one grid point: action density,
// propagation velocities and the derivative coefficients.
class Point {
public:
    Point(int mdc, int msc, bool fulcir, float first, float ddir, std::uint32_t seed) : rng_(seed) {
        EXPECT_LE(static_cast<std::size_t>(mdc) * msc, maxbins);
        auto& c3 = m_.swcomm3;
        c3.mdc = mdc;
        c3.msc = msc;
        c3.mcgrd = mcgrd;
        c3.fulcir = fulcir;
        c3.pi = std::numbers::pi_v<float>;
        c3.ddir = ddir;
        c3.ixcgrd(1) = 7;
        c3.iycgrd(1) = 5;
        c3.kcgrd(1) = 4;
        c3.kcgrd(2) = 3;
        c3.kcgrd(3) = 5;
        const auto n = static_cast<std::size_t>(mdc);
        spcdir_.resize(6 * n);
        for (std::size_t id = 0; id < n; ++id) {
            const float dir = first + (static_cast<float>(id) * ddir);
            spcdir_[id] = dir;
            spcdir_[id + n] = std::cos(dir);
            spcdir_[id + (2 * n)] = std::sin(dir);
            spcdir_[id + (3 * n)] = std::cos(dir) * std::cos(dir);
            spcdir_[id + (4 * n)] = std::sin(dir) * std::cos(dir);
            spcdir_[id + (5 * n)] = std::sin(dir) * std::sin(dir);
        }
        for (int is = 0; is < msc; ++is) {
            const double f = 0.04 * std::pow(1.1, is);
            spcsig_.push_back(static_cast<float>(2. * std::numbers::pi * f));
        }
        const std::size_t bins = n * msc;
        std::uniform_real_distribution<float> density(0.F, 2.F);
        std::uniform_real_distribution<float> velocity(-12.F, 12.F);
        std::uniform_real_distribution<float> coefficient(-0.05F, 0.05F);
        std::uniform_real_distribution<float> source(-1.E-3F, 1.E-3F);
        for (std::size_t k = 0; k < bins * mcgrd; ++k) {
            ac2_.push_back(density(rng_));
        }
        for (std::size_t k = 0; k < bins * micmax; ++k) {
            cax_.push_back(velocity(rng_));
            cay_.push_back(velocity(rng_));
        }
        for (int k = 0; k < micmax; ++k) {
            rdx_.push_back(coefficient(rng_));
            rdy_.push_back(coefficient(rng_));
        }
        for (std::size_t k = 0; k < bins; ++k) {
            reflso_.push_back(source(rng_));
        }
    }

    [[nodiscard]] int mdc() const { return m_.swcomm3.mdc; }
    [[nodiscard]] int msc() const { return m_.swcomm3.msc; }
    [[nodiscard]] std::size_t bins() const {
        return static_cast<std::size_t>(mdc()) * static_cast<std::size_t>(msc());
    }
    std::mt19937& rng() { return rng_; }

    // Port and reference on the bins anybin, 1 or 0, from REFLTST true and
    // then false.
    Outcome run(const Geometry& g, const Options& o, const std::vector<int>& anybin) {
        Outcome out;
        std::uniform_real_distribution<float> transmission(0.F, o.obredf);
        std::vector<float> obredf(2 * bins(), 1.F);
        const std::size_t link = static_cast<std::size_t>(o.ilink - 1) * bins();
        for (std::size_t k = link; k < link + bins(); ++k) {
            obredf[k] = o.obredf > 0.F ? transmission(rng_) : 0.F;
        }
        std::array<bool, maxbins> on{};
        for (std::size_t k = 0; k < bins(); ++k) {
            on.at(k) = anybin.at(k) != 0;
        }
        for (const bool initial : {true, false}) {
            std::vector<float> reflso = reflso_;
            std::vector<float> reflso_ref = reflso_;
            float ref0 = o.ref0;
            float ref0_ref = o.ref0;
            bool refltst = initial;
            int refltst_ref = initial ? 1 : 0;

            differential::store(m_);
            fortran::Io io;
            reflect(m_, io, ac2_.data(), reflso.data(), g.x1, g.y1, g.x2, g.y2, g.x3, g.y3, g.x4,
                    g.y4, cax_.data(), cay_.data(), rdx_.data(), rdy_.data(), o.ilink, ref0,
                    o.lrefdiff, o.pown, on.data(), o.lrfrd, spcsig_.data(), spcdir_.data(), o.fd[0],
                    o.fd[1], o.fd[2], o.fd[3], obredf.data(), refltst);
            reflect_(ac2_.data(), reflso_ref.data(), &g.x1, &g.y1, &g.x2, &g.y2, &g.x3, &g.y3,
                     &g.x4, &g.y4, cax_.data(), cay_.data(), rdx_.data(), rdy_.data(), &o.ilink,
                     &ref0_ref, &o.lrefdiff, &o.pown, anybin.data(), &o.lrfrd, spcsig_.data(),
                     spcdir_.data(), &o.fd[0], &o.fd[1], &o.fd[2], &o.fd[3], obredf.data(),
                     &refltst_ref);
            model::Modules after{};
            differential::load(after);

            std::string report = differential::mismatches<float>(reflso, reflso_ref);
            if (!report.empty()) {
                out.mismatches += " REFLSO: " + report;
            }
            report = differential::mismatches<float>(std::span(&ref0, 1), std::span(&ref0_ref, 1));
            if (!report.empty()) {
                out.mismatches += " REF0: " + report;
            }
            if (refltst != (refltst_ref != 0)) {
                out.mismatches += " REFLTST differs from " + std::to_string(int{initial});
            }
            const auto state = differential::differences(m_, after);
            if (!state.empty()) {
                out.mismatches += " module state: " + state.front();
            }
            if (initial) {
                out.reflected = reflso != reflso_;
                out.exceeded = !refltst;
            }
        }
        return out;
    }

    std::vector<int> all() const { return std::vector<int>(bins(), 1); }

private:
    model::Modules m_{};
    std::mt19937 rng_;
    std::vector<float> spcdir_;
    std::vector<float> spcsig_;
    std::vector<float> ac2_;
    std::vector<float> cax_;
    std::vector<float> cay_;
    std::vector<float> rdx_;
    std::vector<float> rdy_;
    std::vector<float> reflso_;
};

// A full circle of mdc directions, the first at half a bin, or at first.
Point circle(int mdc, int msc, std::uint32_t seed, float first = -1.F) {
    const float ddir = (2.F * std::numbers::pi_v<float>) / static_cast<float>(mdc);
    return {mdc, msc, true, first < 0.F ? 0.5F * ddir : first, ddir, seed};
}

// A sector of mdc directions from lower to upper degrees.
Point sector(int mdc, int msc, float lower, float upper, std::uint32_t seed) {
    const float deg = std::numbers::pi_v<float> / 180.F;
    const float ddir = ((upper - lower) * deg) / static_cast<float>(mdc);
    return {mdc, msc, false, (lower * deg) + (0.5F * ddir), ddir, seed};
}

// Sides at every 7.5 degrees and at random angles, both ways round, across
// links 1 and 2, and shifted along themselves.
std::vector<std::pair<Geometry, int>> sides(std::mt19937& rng) {
    std::vector<std::pair<Geometry, int>> result;
    std::uniform_real_distribution<double> angle(-std::numbers::pi, std::numbers::pi);
    std::uniform_real_distribution<double> shift(-0.45, 0.45);
    for (int k = 0; k < 48; ++k) {
        const double theta = k < 24 ? k * std::numbers::pi / 24. : angle(rng);
        const int ilink = 1 + (k % 2);
        result.emplace_back(crossing(ilink, 500., 300., 100., theta, 160.), ilink);
        result.emplace_back(crossing(ilink, 500., 300., 100., theta + std::numbers::pi, 160.),
                            ilink);
        result.emplace_back(crossing(ilink, 3.25, 51.5, 0.01, theta, 0.02, shift(rng)), ilink);
    }
    return result;
}

void expect(const Outcome& out, const char* what, int k) {
    EXPECT_EQ(out.mismatches, "") << what << ", case " << k;
}

TEST(Reflect, Specular) {
    for (const int mdc : {36, 24, 37}) {
        Point p = circle(mdc, 10, static_cast<std::uint32_t>(mdc));
        const auto geometry = sides(p.rng());
        int reflected = 0;
        for (std::size_t k = 0; k < geometry.size(); ++k) {
            Options o;
            o.ilink = geometry[k].second;
            o.ref0 = k % 3 == 0 ? 1.F : 0.45F;
            const Outcome out = p.run(geometry[k].first, o, p.all());
            expect(out, "specular", static_cast<int>(k));
            reflected += out.reflected ? 1 : 0;
        }
        EXPECT_EQ(reflected, static_cast<int>(geometry.size()));
    }
}

TEST(Reflect, ScatteringFilters) {
    for (const bool full : {true, false}) {
        for (const int mdc : {36, 25, 2, 3}) {
            Point p = full ? circle(mdc, 6, 3) : sector(mdc, 6, -75.F, 80.F, 5);
            const auto geometry = sides(p.rng());
            int k = 0;
            for (const float pown : {0.F, 0.5F, 1.F, 2.F, 2.5F, 4.F, 50.F, 1000.F}) {
                for (std::size_t j = 0; j < geometry.size(); j += 7) {
                    Options o;
                    o.ilink = geometry[j].second;
                    o.lrefdiff = 1;
                    o.pown = pown;
                    expect(p.run(geometry[j].first, o, p.all()), "scattering", k++);
                }
            }
        }
    }
}

TEST(Reflect, FrequencyDependent) {
    const std::array<std::array<float, 4>, 7> sets{{
        {0.5F, 0.8F, 2.F, 1.2F},
        {0.3F, 0.1F, 1.F, 0.8F},
        {1.2F, 0.1F, 5.F, 1.F},
        {-0.2F, 0.1F, 2.F, 1.F},
        {0.5F, -0.4F, 3.F, 1.F},
        {0.5F, 0.3F, 0.F, 1.F},
        {0.6F, 0.F, 2.F, 1.F},
    }};
    for (const bool full : {true, false}) {
        Point p = full ? circle(36, 12, 9) : sector(30, 12, 20.F, 170.F, 11);
        const auto geometry = sides(p.rng());
        int k = 0;
        for (const auto& fd : sets) {
            for (const int lrefdiff : {0, 1}) {
                for (std::size_t j = 0; j < geometry.size(); j += 11) {
                    Options o;
                    o.ilink = geometry[j].second;
                    o.ref0 = 0.25F;
                    o.lrefdiff = lrefdiff;
                    o.pown = 2.F;
                    o.lrfrd = 1;
                    o.fd = fd;
                    o.obredf = 0.F;
                    const Outcome out = p.run(geometry[j].first, o, p.all());
                    expect(out, "frequency dependent", k++);
                    EXPECT_FALSE(out.exceeded);
                }
            }
        }
    }
}

TEST(Reflect, ReflectionAndTransmission) {
    Point p = circle(36, 8, 13);
    const auto geometry = sides(p.rng());
    int exceeded = 0;
    for (std::size_t k = 0; k < geometry.size(); k += 5) {
        Options o;
        o.ilink = geometry[k].second;
        o.ref0 = 0.7F;
        o.obredf = 0.4F;
        o.lrfrd = k % 2 == 0 ? 1 : 0;
        const Outcome out = p.run(geometry[k].first, o, p.all());
        expect(out, "transmission", static_cast<int>(k));
        exceeded += out.exceeded ? 1 : 0;
    }
    EXPECT_GT(exceeded, 0);
}

TEST(Reflect, Sectors) {
    const std::array<std::array<float, 2>, 5> limits{{
        {-60.F, 60.F},
        {30.F, 150.F},
        {-170.F, -10.F},
        {100.F, 340.F},
        {0.F, 359.F},
    }};
    int k = 0;
    int reflected = 0;
    for (const auto& limit : limits) {
        Point p = sector(24, 6, limit[0], limit[1], static_cast<std::uint32_t>(k + 17));
        const auto geometry = sides(p.rng());
        for (std::size_t j = 0; j < geometry.size(); j += 2) {
            Options o;
            o.ilink = geometry[j].second;
            o.lrefdiff = static_cast<int>(j % 4 / 2);
            const Outcome out = p.run(geometry[j].first, o, p.all());
            expect(out, "sector", k++);
            reflected += out.reflected ? 1 : 0;
        }
    }
    EXPECT_GT(reflected, 0);
}

TEST(Reflect, FirstDirections) {
    // Full circles whose first direction is 0, negative or beyond 2 pi.
    int k = 0;
    for (const float first : {0.F, 1.F, 3.F, 6.1F, 7.F}) {
        Point p = circle(36, 4, 19, first);
        const auto geometry = sides(p.rng());
        for (std::size_t j = 0; j < geometry.size(); j += 3) {
            Options o;
            o.ilink = geometry[j].second;
            o.lrefdiff = static_cast<int>(j % 2);
            o.pown = 4.F;
            expect(p.run(geometry[j].first, o, p.all()), "first direction", k++);
        }
    }
    const float ddir = (2.F * std::numbers::pi_v<float>) / 36.F;
    Point p(36, 4, true, -std::numbers::pi_v<float>, ddir, 23);
    const auto geometry = sides(p.rng());
    for (std::size_t j = 0; j < geometry.size(); j += 3) {
        Options o;
        o.ilink = geometry[j].second;
        expect(p.run(geometry[j].first, o, p.all()), "first direction -pi", k++);
    }
}

TEST(Reflect, InLineSides) {
    // Grid point 1 on the line through the side, so that the side has no
    // side of the grid point to face.
    Point p = circle(36, 6, 29);
    const std::array<Geometry, 5> geometry{{
        {500.F, 300.F, 400.F, 300.F, 470.F, 300.F, 560.F, 300.F},
        {500.F, 300.F, 400.F, 300.F, 560.F, 300.F, 470.F, 300.F},
        {500.F, 300.F, 500.F, 220.F, 500.F, 250.F, 500.F, 340.F},
        {500.F, 300.F, 400.F, 300.F, 497.F, 296.F, 506.F, 308.F},
        {500.F, 300.F, 400.F, 300.F, 506.F, 308.F, 497.F, 296.F},
    }};
    int k = 0;
    for (const auto& g : geometry) {
        for (const int lrefdiff : {0, 1}) {
            Options o;
            o.lrefdiff = lrefdiff;
            const Outcome out = p.run(g, o, p.all());
            expect(out, "in line", k++);
            EXPECT_TRUE(out.reflected);
        }
    }
}

TEST(Reflect, Sweeps) {
    Point p = circle(36, 8, 31);
    const auto geometry = sides(p.rng());
    std::bernoulli_distribution half(0.5);
    int k = 0;
    for (int sweep = 0; sweep <= 5; ++sweep) {
        std::vector<int> anybin(p.bins());
        for (std::size_t b = 0; b < anybin.size(); ++b) {
            const int id = static_cast<int>(b % 36);
            bool on = false;
            if (sweep < 4) {
                on = id >= 9 * sweep && id < 9 * (sweep + 1);
            } else if (sweep == 4) {
                on = half(p.rng());
            }
            anybin[b] = on ? 1 : 0;
        }
        for (std::size_t j = 0; j < geometry.size(); j += 4) {
            Options o;
            o.ilink = geometry[j].second;
            o.lrefdiff = static_cast<int>(j % 8 / 4);
            const Outcome out = p.run(geometry[j].first, o, anybin);
            expect(out, "sweep", k++);
            if (sweep == 5) {
                EXPECT_FALSE(out.reflected);
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
