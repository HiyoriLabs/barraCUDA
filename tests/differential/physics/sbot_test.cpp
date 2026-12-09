// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SBOT against the reference, for no friction and each friction formulation
// (IBOT 1 JONSWAP, 2 Collins, 3 Madsen, 4 JONSWAP varying with the
// directional spreading and 5 Smith's ripples), with coefficients from PBOT
// or from FRCOEF, with and without currents and Collins' term for them, whose
// coefficient may be zero, and with and without the test-point output. Some
// points are dry. Madsen's roughness is sometimes zero, of either sign, and
// the orbits are drawn over four decades either side of the roughness. Some
// frequencies have no energy and some all of it in one direction, for the
// spreading. For the ripples, the start of each run of iterations computes
// the friction factor, otherwise it comes from FRCOEF, and the mobility is
// drawn over five decades so that the bed is flat, rippled or in sheet flow,
// rippled beds having mobilities either side of 10. Some beds have a Shields
// parameter, or a relative roughness, within 1E-6 to 0.1 of its threshold.
// Each sweep direction
// meets points that are and are not the first of their sweep, which alone
// store the ripples' friction factor. Depths range from shallow to deep for
// every frequency. The directions of a sweep may wrap around, be empty or
// overlap themselves, the matrices start with zeros of both signs, and some
// sweeps stop short of the highest frequency.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/sbot.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void sbot_(const float* abrbot, const float* dep2, const float* ecos, const float* esin,
                      const float* ac2, float* imatda, const float* kwave, const float* spcsig,
                      const float* ubot, const float* ux2, const float* uy2, const int* idcmin,
                      const int* idcmax, const int* it, const int* iter, const int* swpdir,
                      float* plbtfr, const int* isstop, float* dissc1, const int* varfr,
                      float* frcoef);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// What the matrices and dissipation hold before SBOT adds to them.
float initial(std::mt19937& rng) {
    const float u = uniform(rng, 0.F, 1.F);
    if (u < 0.05F) {
        return 0.F;
    }
    if (u < 0.1F) {
        return -0.F;
    }
    return uniform(rng, -10.F, 10.F);
}

// The arrays SBOT adds to or sets.
struct Matrices {
    std::vector<float> imatda;
    std::vector<float> plbtfr;
    std::vector<float> dissc1;
    std::vector<float> frcoef;

    void append_to(Matrices& all) const {
        all.imatda.insert(all.imatda.end(), imatda.begin(), imatda.end());
        all.plbtfr.insert(all.plbtfr.end(), plbtfr.begin(), plbtfr.end());
        all.dissc1.insert(all.dissc1.end(), dissc1.begin(), dissc1.end());
        all.frcoef.insert(all.frcoef.end(), frcoef.begin(), frcoef.end());
    }
};

// A coefficient or roughness, sometimes zero of either sign.
float maybe_zero(std::mt19937& rng, float lo, float hi) {
    const float u = uniform(rng, 0.F, 1.F);
    if (u < 0.1F) {
        return u < 0.05F ? 0.F : -0.F;
    }
    return log_uniform(rng, lo, hi);
}

void check_grid(int msc, int mdc, float flow, float fhigh) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    m.swcomm4.nptst = 3;
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto bins = static_cast<std::size_t>(mdc);
    const auto nmsc = static_cast<std::size_t>(msc);
    const std::size_t spectrum = bins * nmsc;
    const auto points = static_cast<std::size_t>(mcgrd);
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);
    const std::size_t columns = nmsc * model::Swcomm3::micmax;

    // Values to start the matrices with, drawn once: the C++ side is built
    // for debugging, and drawing every element every sample is slow.
    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    Matrices port_all;
    Matrices reference_all;
    const int samples = 720;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        c.ibot = sample % 6;
        const int varfr = (sample / 6) % 2;
        c.icur = (sample / 12) % 2;
        m.swcomm4.testfl = (sample / 24) % 2 == 1;
        c.nstatc = (sample / 48) % 2;
        m.swcomm4.iptst = 1 + (sample / 96) % m.swcomm4.nptst;
        int it = 1 + std::uniform_int_distribution<int>(0, 2)(rng) / 2;
        int iter = 1 + std::uniform_int_distribution<int>(0, 2)(rng) / 2;
        // The point is the first of its sweep, or one place off.
        const int swpdir = 1 + (sample / 2) % 4;
        c.mxc = std::uniform_int_distribution<int>(1, 4)(rng);
        c.ixcgrd(1) = std::uniform_int_distribution<int>(0, 1)(rng) == 0 ? 1 : c.mxc;
        c.ixcgrd(1) += std::uniform_int_distribution<int>(0, 3)(rng) == 0 ? 1 : 0;
        c.iycgrd(1) = 1 + std::uniform_int_distribution<int>(0, 2)(rng) / 2;

        for (int i = 1; i <= model::Swcomm3::mbot; ++i) {
            c.pbot(i) = uniform(rng, 0.F, 1.F);
        }
        c.pbot(1) = uniform(rng, 0.F, 1.F) < 0.5F ? -uniform(rng, 0.F, 0.1F)
                                                  : log_uniform(rng, 1.E-3F, 0.1F);
        c.pbot(2) = log_uniform(rng, 1.E-3F, 0.1F);
        c.pbot(3) = uniform(rng, 0.01F, 0.1F);
        c.pbot(4) = uniform(rng, -1.F, 0.5F);
        c.pbot(5) = maybe_zero(rng, 1.E-3F, 1.F);
        float abrbot = log_uniform(rng, 1.E-3F, 10.F);
        float ubot = log_uniform(rng, 1.E-3F, 3.F);
        // FRCOEF(KCGRD(1)) for a ripple bed placed near a threshold.
        float fw_k1 = -1.F;
        if (c.ibot == 4) {
            c.pbot(6) = uniform(rng, 0.01F, 0.1F);
            c.pbot(7) = uniform(rng, 0.01F, 0.1F);
            c.pbot(8) = uniform(rng, 0.F, 40.F);
            c.pbot(9) = c.pbot(8) + uniform(rng, 0.F, 40.F);
        } else if (c.ibot == 5) {
            // Relative density and grain size; the orbital velocity follows
            // from the mobility PHI.
            c.pbot(6) = uniform(rng, 1.5F, 3.F);
            c.pbot(7) = log_uniform(rng, 5.E-5F, 3.E-3F);
            const float s = c.pbot(6);
            const float d = c.pbot(7);
            const float scale = ((s - 1.F) * c.grav) * d;
            float phi = log_uniform(rng, 0.1F, 1.E4F);
            ubot = math::sqrt(phi * scale);
            abrbot = ubot * log_uniform(rng, 0.5F, 20.F);
            // A quarter of the beds have a Shields parameter, and another
            // quarter (flat, at the first iteration) a relative roughness
            // 2.5 D / ABRBOT, within 1E-6 to 0.1 either side of its
            // threshold: the critical Shields parameter or 0.63.
            const float mode = uniform(rng, 0.F, 1.F);
            const float offset =
                (uniform(rng, 0.F, 1.F) < 0.5F ? -1.F : 1.F) * log_uniform(rng, 1.E-6F, 0.1F);
            const float dast =
                math::pow((c.grav * (s - 1.F)) / (1.36E-6F * 1.36E-6F), 1.F / 3.F) * d;
            const float thetac = (0.3F / (1.F + (1.2F * dast))) +
                                 (0.055F * (1.F - math::pow(2.718F, -(0.02F * dast))));
            if (mode < 0.25F) {
                (c.nstatc == 1 ? it : iter) = 2;
                fw_k1 = log_uniform(rng, 0.01F, 0.3F);
                phi = (thetac * (1.F + offset)) / (0.5F * fw_k1);
                ubot = math::sqrt(phi * scale);
            } else if (mode < 0.5F) {
                (c.nstatc == 1 ? it : iter) = 1;
                phi = (thetac * log_uniform(rng, 0.01F, 0.9F)) / 0.15F;
                ubot = math::sqrt(phi * scale);
                abrbot = (2.5F * d) / (0.63F * (1.F + offset));
            }
        }
        // Collins' current term is off at a zero coefficient, which shows in
        // the sign of a zero friction from a coefficient of -0 (below).
        if (sample % 7 == 3) {
            c.pbot(1) = 0.F;
        }
        differential::store(m);

        // Depth and velocities at KCGRD(1), among others SBOT must not read.
        const float u = uniform(rng, 0.F, 1.F);
        const float depth = log_uniform(rng, 0.1F, 500.F);
        std::vector<float> dep2(points);
        std::vector<float> ubots(points);
        std::vector<float> ux2(points);
        std::vector<float> uy2(points);
        std::vector<float> frcoef(points);
        for (std::size_t i = 0; i < points; ++i) {
            dep2[i] = log_uniform(rng, 0.1F, 500.F);
            ubots[i] = log_uniform(rng, 1.E-3F, 3.F);
            ux2[i] = uniform(rng, -2.F, 2.F);
            uy2[i] = uniform(rng, -2.F, 2.F);
            frcoef[i] = maybe_zero(rng, 1.E-3F, 0.5F);
        }
        dep2[k1] = u < 0.05F ? 0.F : (u < 0.1F ? -depth : depth);
        ubots[k1] = ubot;
        if (fw_k1 > 0.F) {
            frcoef[k1] = fw_k1;
        }
        if (sample % 7 == 3) {
            frcoef[k1] = -0.F;
        }

        // The spectrum at KCGRD(1), among others SBOT must not read.
        std::vector<float> ac2(spectrum * points);
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.05F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        // Some frequencies carry no energy, others all of it in one
        // direction, where the spreading rounds to either side of zero.
        std::uniform_int_distribution<std::size_t> direction(0, bins - 1);
        for (std::size_t is = 0; is < nmsc; ++is) {
            const float v = uniform(rng, 0.F, 1.F);
            if (v < 0.2F) {
                const std::size_t keep = direction(rng);
                for (std::size_t id = 0; id < bins; ++id) {
                    point[id + (bins * is)] = 0.F;
                }
                if (v >= 0.1F) {
                    point[keep + (bins * is)] = log_uniform(rng, 1.E-6F, 1.F);
                }
            }
        }
        // With IBOT 4, an infinite density in some samples: the ratio of the
        // spreading is then inf/inf, NaN, which MIN(1.,...) drops.
        if (c.ibot == 4 && sample % 4 == 0) {
            point[bins * (nmsc / 2)] = std::numeric_limits<float>::infinity();
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        // Wave numbers at the point, then other points'.
        std::vector<float> kwave(columns);
        std::vector<float> cgo(columns);
        std::vector<float> n(nmsc);
        std::vector<float> nd(nmsc);
        kscip1(m, io, msc, grid.spcsig.data(), depth, kwave.data(), cgo.data(), n.data(),
               nd.data());
        for (std::size_t i = nmsc; i < columns; ++i) {
            kwave[i] = log_uniform(rng, 1.E-3F, 10.F);
        }

        std::vector<int> idcmin(nmsc);
        std::vector<int> idcmax(nmsc);
        std::uniform_int_distribution<int> first(1 - mdc / 2, mdc);
        std::uniform_int_distribution<int> count(0, mdc + 2);
        for (std::size_t is = 0; is < nmsc; ++is) {
            idcmin[is] = first(rng);
            idcmax[is] = idcmin[is] + count(rng) - 1;
        }
        const int isstop =
            sample % 5 == 0 ? std::uniform_int_distribution<int>(0, msc - 1)(rng) : msc;

        Matrices port;
        port.imatda.resize(spectrum);
        port.plbtfr.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        port.dissc1.resize(spectrum * model::Swcomm3::mdisp);
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array : {&port.imatda, &port.plbtfr, &port.dissc1}) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        port.frcoef = frcoef;
        Matrices reference = port;

        sbot(m, io, abrbot, dep2.data(), grid.ecos(), grid.esin(), ac2.data(), port.imatda.data(),
             kwave.data(), grid.spcsig.data(), ubots.data(), ux2.data(), uy2.data(), idcmin.data(),
             idcmax.data(), it, iter, swpdir, port.plbtfr.data(), isstop, port.dissc1.data(),
             varfr == 1, port.frcoef.data());
        sbot_(&abrbot, dep2.data(), grid.ecos(), grid.esin(), ac2.data(), reference.imatda.data(),
              kwave.data(), grid.spcsig.data(), ubots.data(), ux2.data(), uy2.data(), idcmin.data(),
              idcmax.data(), &it, &iter, &swpdir, reference.plbtfr.data(), &isstop,
              reference.dissc1.data(), &varfr, reference.frcoef.data());
        port.append_to(port_all);
        reference.append_to(reference_all);
    }
    EXPECT_EQ(differential::mismatches<float>(port_all.imatda, reference_all.imatda), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.plbtfr, reference_all.plbtfr), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.dissc1, reference_all.dissc1), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.frcoef, reference_all.frcoef), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Sbot, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(10, 7, 0.05F, 0.6F);
    check_grid(3, 4, 0.05F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
