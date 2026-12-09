// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The service routines of the exact quadruplets (serv_xnl4v5.f90) against
// the reference: Y_GAULEG, Z_CMPCG, Z_INTP1, Z_POLYAREA, Z_STEPS, Z_ROOT2,
// Z_UPPER and Z_WNUMB, over deep and shallow water, ascending and
// descending data, every error of Z_INTP1, and every ending of Z_ROOT2's
// iteration with and without its test output.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "physics/serv_xnl4v5.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"

namespace barracuda::swan {
namespace {

namespace dio = differential::io;
using differential::mismatches;

float uniform(std::mt19937& rng, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

std::vector<float> uniforms(std::mt19937& rng, int n, float lo, float hi) {
    std::vector<float> v(static_cast<std::size_t>(n));
    for (float& x : v) {
        x = uniform(rng, lo, hi);
    }
    return v;
}

TEST(YGauleg, MatchesReference) {
    std::mt19937 rng(5101);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int n = 1; n <= 24; ++n) {
        for (int sample = 0; sample < 4; ++sample) {
            float x1 = sample == 0 ? -1.F : uniform(rng, -3.F, 3.F);
            float x2 = sample == 0 ? 1.F : uniform(rng, -3.F, 3.F);
            if (sample == 3) {
                std::swap(x1, x2);
            }
            std::vector<float> port_x(static_cast<std::size_t>(n), -1.F);
            std::vector<float> port_w = port_x;
            std::vector<float> ref_x = port_x;
            std::vector<float> ref_w = port_x;
            y_gauleg(x1, x2, port_x.data(), port_w.data(), n);
            __serv_xnl4v5_MOD_y_gauleg(&x1, &x2, ref_x.data(), ref_w.data(), &n);
            EXPECT_EQ(mismatches<float>(port_x, ref_x), "") << "n " << n << ", x1 " << x1;
            EXPECT_EQ(mismatches<float>(port_w, ref_w), "") << "n " << n << ", x1 " << x1;
        }
    }
}

// Radian frequencies from 0.03 to 1 Hz, and depths from dry to deep water.
TEST(ZWnumbAndZCmpcg, MatchReference) {
    std::mt19937 rng(5102);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const float grav = 9.81F;
    std::vector<float> sigmas = {0.F, -1.F, 0.2F, 6.F};
    std::vector<float> depths = {0.F, -2.F, 0.5F, 1000.F};
    for (int sample = 0; sample < 400; ++sample) {
        sigmas.push_back(2.F * 3.14159265F * uniform(rng, 0.03F, 1.F));
        depths.push_back(math::exp(uniform(rng, math::log(0.05F), math::log(1000.F))));
    }
    std::vector<float> port_k;
    std::vector<float> ref_k;
    std::vector<float> port_cg;
    std::vector<float> ref_cg;
    for (const float sigma : sigmas) {
        for (std::size_t id = 0; id < depths.size(); id += 7) {
            const float depth = depths[id];
            port_k.push_back(z_wnumb(sigma, depth, grav));
            ref_k.push_back(__serv_xnl4v5_MOD_z_wnumb(&sigma, &depth, &grav));
            float cg = 0.F;
            z_cmpcg(sigma, depth, grav, cg);
            port_cg.push_back(cg);
            __serv_xnl4v5_MOD_z_cmpcg(&sigma, &depth, &grav, &cg);
            ref_cg.push_back(cg);
        }
    }
    EXPECT_EQ(mismatches<float>(port_k, ref_k), "");
    EXPECT_EQ(mismatches<float>(port_cg, ref_cg), "");
}

TEST(ZPolyarea, MatchesReference) {
    std::mt19937 rng(5103);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int npol = 0; npol <= 40; ++npol) {
        for (int sample = 0; sample < 5; ++sample) {
            // A star-shaped polygon about a random centre, or random points.
            std::vector<float> x(static_cast<std::size_t>(std::max(npol, 1)));
            std::vector<float> y = x;
            const float cx = uniform(rng, -5.F, 5.F);
            const float cy = uniform(rng, -5.F, 5.F);
            for (int i = 0; i < npol; ++i) {
                const float angle = (6.2831853F * static_cast<float>(i)) / static_cast<float>(npol);
                const float r = sample == 4 ? uniform(rng, -3.F, 3.F) : uniform(rng, 0.5F, 2.F);
                x[static_cast<std::size_t>(i)] = cx + (r * math::cos(angle));
                y[static_cast<std::size_t>(i)] = cy + (r * math::sin(angle));
            }
            float port = -1.F;
            float ref = -1.F;
            z_polyarea(x.data(), y.data(), npol, port);
            __serv_xnl4v5_MOD_z_polyarea(x.data(), y.data(), &npol, &ref);
            EXPECT_EQ(differential::bits(port), differential::bits(ref)) << "npol " << npol;
        }
    }
}

TEST(ZSteps, MatchesReference) {
    std::mt19937 rng(5104);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int nx = 0; nx <= 30; ++nx) {
        std::vector<float> x(static_cast<std::size_t>(std::max(nx, 1)));
        float value = uniform(rng, 0.1F, 1.F);
        for (float& xi : x) {
            xi = value;
            value *= uniform(rng, 1.01F, 1.2F);
        }
        // With two values, Z_STEPS keeps the second width it is given.
        const std::vector<float> start = uniforms(rng, std::max(nx, 1), -1.F, 1.F);
        std::vector<float> port = start;
        std::vector<float> ref = start;
        z_steps(x.data(), port.data(), nx);
        __serv_xnl4v5_MOD_z_steps(x.data(), ref.data(), &nx);
        EXPECT_EQ(mismatches<float>(port, ref), "") << "nx " << nx;
    }
}

TEST(ZUpper, MatchesReference) {
    for (const std::string& text :
         {std::string("dstep"), std::string("F_dMax 2.5"), std::string("Logging{}[]`@~ 09azAZ"),
          std::string(""), std::string("\x7f\x80\xe9\xff mixed", 10)}) {
        std::string port = text;
        std::string ref = text;
        z_upper(port);
        __serv_xnl4v5_MOD_z_upper(ref.data(), ref.size());
        EXPECT_EQ(port, ref) << text;
    }
}

struct Intp1Case {
    std::string name;
    std::vector<float> x1;
    std::vector<float> y1;
    std::vector<float> x2;
};

// Every error of Z_INTP1, whose messages go to standard output, and
// interpolation within, below and beyond the data.
TEST(ZIntp1, MatchesReference) {
    std::mt19937 rng(5105);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<float> up = {0.1F, 0.4F, 0.4F, 0.9F, 1.6F, 2.5F};
    const std::vector<float> down = {2.5F, 1.6F, 0.9F, 0.4F, 0.1F};
    const std::vector<float> values = {3.F, -1.F, 2.F, 7.F, 0.5F, 4.F};
    std::vector<Intp1Case> cases = {
        {"one point", {0.3F}, {5.F}, {0.1F, 0.2F, 0.9F}},
        {"constant x1", {0.3F, 0.3F, 0.3F}, {1.F, 2.F, 3.F}, {0.1F, 0.2F}},
        {"equal ends of x1", {0.3F, 0.5F, 0.3F}, {1.F, 2.F, 3.F}, {0.1F, 0.2F}},
        {"constant x2", up, values, {0.5F, 0.5F, 0.5F}},
        {"one point x2", up, values, {0.5F}},
        {"x1 not ascending", {0.1F, 0.5F, 0.3F, 0.9F}, {1.F, 2.F, 3.F, 4.F}, {0.2F, 0.4F}},
        {"x2 not ascending", up, values, {0.2F, 0.6F, 0.5F, 1.9F}},
        {"x1 not descending", {0.9F, 0.3F, 0.5F, 0.1F}, {1.F, 2.F, 3.F, 4.F}, {0.6F, 0.2F}},
        {"x2 not descending", down, {1.F, 2.F, 3.F, 4.F, 5.F}, {2.F, 0.6F, 0.7F, 0.2F}},
        {"descending", down, {1.F, 2.F, 3.F, 4.F, 5.F}, {2.6F, 2.F, 0.6F, 0.2F, 0.05F}},
        {"below, within and beyond", up, values, {0.F, 0.1F, 0.25F, 0.4F, 1.F, 2.4F, 3.F}},
        {"within", up, values, {0.2F, 0.4F, 2.4F}},
    };
    for (int sample = 0; sample < 6; ++sample) {
        std::vector<float> x1 = uniforms(rng, 4 + sample, 0.05F, 1.F);
        std::vector<float> x2 = uniforms(rng, 3 + (2 * sample), 0.F, 1.1F);
        std::ranges::sort(x1);
        std::ranges::sort(x2);
        cases.push_back(
            {"random " + std::to_string(sample), x1, uniforms(rng, 4 + sample, -1.F, 1.F), x2});
    }
    for (const Intp1Case& ic : cases) {
        const int n1 = static_cast<int>(ic.x1.size());
        const int n2 = static_cast<int>(ic.x2.size());
        const std::vector<float> start(ic.x2.size(), -9.F);
        std::vector<float> port_y2 = start;
        std::vector<float> ref_y2 = start;
        int port_ierr = -1;
        int ref_ierr = -1;
        test::Case c;
        c.reference = [&] {
            __serv_xnl4v5_MOD_z_intp1(ic.x1.data(), ic.y1.data(), ic.x2.data(), ref_y2.data(), &n1,
                                      &n2, &ref_ierr);
        };
        c.port = [&](model::Modules& /*m*/, fortran::Io& io) {
            z_intp1(io, ic.x1.data(), ic.y1.data(), ic.x2.data(), port_y2.data(), n1, n2,
                    port_ierr);
        };
        c.outputs = [&] {
            std::string report = mismatches<float>(port_y2, ref_y2);
            if (port_ierr != ref_ierr) {
                report += " ierr " + std::to_string(port_ierr) + " and " + std::to_string(ref_ierr);
            }
            return report;
        };
        EXPECT_EQ(test::compare(ic.name, c), "") << ic.name;
    }
}

float square_minus_two(const float* x) {
    return (*x * *x) - 2.F;
}

float cubic(const float* x) {
    return (*x * (*x * *x)) - *x - 1.F;
}

float linear_half(const float* x) {
    return *x - 0.5F;
}

float linear_one(const float* x) {
    return *x - 1.F;
}

// Changes sign without a zero.
float step(const float* x) {
    return *x < 0.3F ? -1.F : 1.F;
}

// So small that the products in Ridders' step underflow.
float tiny(const float* x) {
    return 1.e-24F * (*x - 0.3F);
}

using Func = float (*)(const float*);

struct RootCase {
    std::string name;
    Func func;
    float x1;
    float x2;
    float xacc;
    int iprint;
    // Whether a file is connected to unit iprint.
    bool open;
};

TEST(ZRoot2, MatchesReference) {
    constexpr int kUnit = 70;
    const std::vector<RootCase> cases = {
        {"converges", square_minus_two, 0.F, 2.F, 1.e-6F, 0, false},
        {"converges, swapped, output", square_minus_two, 2.F, 0.F, 1.e-6F, kUnit, true},
        {"converges exactly, output", cubic, 1.F, 2.F, 0.F, kUnit, true},
        {"interval within accuracy", square_minus_two, 0.F, 2.F, 0.5F, kUnit, true},
        {"zero at x1", linear_half, 0.5F, 1.F, 1.e-6F, kUnit, true},
        {"zero at x2", linear_one, 0.F, 1.F, 1.e-6F, kUnit, true},
        {"zero at midpoint", linear_half, 0.F, 1.F, 1.e-6F, kUnit, true},
        // A negative accuracy is never reached.
        {"no zero, maximum iterations", step, 0.F, 1.F, -1.F, kUnit, true},
        {"underflow", tiny, 0.F, 1.F, 1.e-6F, kUnit, true},
        {"unit not open", cubic, 1.F, 2.F, 1.e-5F, kUnit + 1, false},
    };
    for (const RootCase& rc : cases) {
        float port_x = 0.F;
        float ref_x = 0.F;
        int port_ierr = -1;
        int ref_ierr = -1;
        test::Case c;
        c.reference = [&] {
            if (rc.open) {
                (void)dio::reference_open({.unit = rc.iprint, .file = "root.txt"});
            }
            ref_x =
                __serv_xnl4v5_MOD_z_root2(rc.func, &rc.x1, &rc.x2, &rc.xacc, &rc.iprint, &ref_ierr);
            if (rc.open) {
                (void)dio::reference_close(rc.iprint);
            }
        };
        c.port = [&](model::Modules& /*m*/, fortran::Io& io) {
            if (rc.open) {
                (void)io.open({.unit = rc.iprint, .file = "root.txt"});
            }
            port_x = z_root2(
                io, [&](float x) { return rc.func(&x); }, rc.x1, rc.x2, rc.xacc, rc.iprint,
                port_ierr);
            if (rc.open) {
                (void)io.close(rc.iprint);
            }
        };
        c.outputs = [&] {
            std::string report;
            if (port_ierr != ref_ierr) {
                report += "ierr " + std::to_string(port_ierr) + " and " + std::to_string(ref_ierr);
            }
            if (differential::bits(port_x) != differential::bits(ref_x)) {
                report += " root " + std::to_string(port_x) + " and " + std::to_string(ref_x);
            }
            return report;
        };
        EXPECT_EQ(test::compare(rc.name, c), "") << rc.name;
    }
}

// Without a sign change, Z_ROOT2 returns ierr 3 and leaves its result
// undefined, so only ierr is compared.
TEST(ZRoot2, ReportsAnUnbracketedRoot) {
    for (const int iprint : {0, 70}) {
        const float x1 = 2.F;
        const float x2 = 3.F;
        const float xacc = 1.e-6F;
        int port_ierr = -1;
        int ref_ierr = -1;
        test::Case c;
        c.reference = [&] {
            (void)__serv_xnl4v5_MOD_z_root2(square_minus_two, &x1, &x2, &xacc, &iprint, &ref_ierr);
        };
        c.port = [&](model::Modules& /*m*/, fortran::Io& io) {
            (void)z_root2(
                io, [](float x) { return square_minus_two(&x); }, x1, x2, xacc, iprint, port_ierr);
        };
        c.outputs = [&] {
            return port_ierr == ref_ierr && ref_ierr == 3
                       ? std::string()
                       : "ierr " + std::to_string(port_ierr) + " and " + std::to_string(ref_ierr);
        };
        EXPECT_EQ(test::compare("iprint " + std::to_string(iprint), c), "") << iprint;
    }
}

}  // namespace
}  // namespace barracuda::swan
