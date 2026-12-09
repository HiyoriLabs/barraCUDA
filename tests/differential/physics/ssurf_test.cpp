// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSURF against the reference, for each surf-breaking formulation (ISURF 1 to
// 3, 6 and 7 Battjes-Janssen, 4 Thornton-Guza, and 5 and 8 none), with and
// without the frequency dependence of IFRSRF 1, the switch-off of IGEN 4
// after the first iteration and the test-point output. Breaking ranges from
// none to saturated: HM puts the ratio BB of the energy to the breaking
// energy over a quarter to four. Some samples have no energy or negative
// energy, a ratio that is positive in double precision but zero in single,
// a fraction of breakers equal to the ratio or within a subnormal of it, a
// ratio of exactly one, none or all breaking, or a zero HM. The frequency
// dependence's power and range vary about SWAN's defaults, including ranges
// outside the spectrum and empty ones. The directions of a sweep may wrap
// around, be empty or overlap themselves, the matrices start with zeros of
// both signs, and some sweeps stop short of the highest frequency.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/ssurf.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void ssurf_(const float* etot, const float* hm, const float* qb, const float* smebrk,
                       const float* kteta, const float* kmespc, const float* spcsig,
                       const float* ac2, float* imatra, float* imatda, const int* idcmin,
                       const int* idcmax, float* plwbrk, const int* isstop, float* dissc0,
                       float* dissc1, float* disbk, const int* iter);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// What the matrices and dissipation hold before SSURF adds to them.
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

// The arrays SSURF adds to or sets.
struct Matrices {
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> plwbrk;
    std::vector<float> dissc0;
    std::vector<float> dissc1;
    std::vector<float> disbk;

    void append_to(Matrices& all) const {
        all.imatra.insert(all.imatra.end(), imatra.begin(), imatra.end());
        all.imatda.insert(all.imatda.end(), imatda.begin(), imatda.end());
        all.plwbrk.insert(all.plwbrk.end(), plwbrk.begin(), plwbrk.end());
        all.dissc0.insert(all.dissc0.end(), dissc0.begin(), dissc0.end());
        all.dissc1.insert(all.dissc1.end(), dissc1.begin(), dissc1.end());
        all.disbk.insert(all.disbk.end(), disbk.begin(), disbk.end());
    }
};

// The ratio BB = 8 etot / (kteta hm**2) SSURF computes, and the values that
// set it: by default hm is drawn about the breaking height.
struct Breaking {
    float etot = 0.F;
    float hm = 0.F;
    float qb = 0.F;
    float kteta = 1.F;
};

Breaking draw_breaking(std::mt19937& rng, int sample) {
    Breaking b;
    b.kteta = uniform(rng, 0.F, 1.F) < 0.7F ? 1.F : uniform(rng, 1.F, 6.F);
    b.etot = log_uniform(rng, 1.E-6F, 6.F);
    b.hm = math::sqrt((8.F * b.etot) / b.kteta) * log_uniform(rng, 0.5F, 4.F);
    b.qb = uniform(rng, 0.F, 1.F);
    switch (sample % 7) {
        case 0:
            // No energy, or negative energy.
            b.etot = (sample / 7) % 2 == 0 ? 0.F : -log_uniform(rng, 1.E-6F, 1.F);
            break;
        case 1:
            // BB about the smallest single-precision subnormal, and QB
            // either far from it or BB rounded to single precision.
            b.etot = log_uniform(rng, 1.E-37F, 1.E-30F);
            b.hm = log_uniform(rng, 1.E4F, 1.E6F);
            if ((sample / 7) % 2 == 1) {
                const auto hm = static_cast<double>(b.hm);
                b.qb = static_cast<float>((8. * static_cast<double>(b.etot)) /
                                          (static_cast<double>(b.kteta) * (hm * hm)));
            }
            break;
        case 2: {
            // BB exactly representable: QB equal to it, or BB one.
            constexpr std::array<float, 5> powers{0.25F, 0.5F, 1.F, 2.F, 4.F};
            b.kteta = 1.F;
            b.hm = powers.at(static_cast<std::size_t>(sample / 7) % powers.size());
            if ((sample / 7) % 2 == 1) {
                b.etot = 0.125F * (b.hm * b.hm);
            } else {
                b.etot = uniform(rng, 0.F, 0.125F) * (b.hm * b.hm);
                b.qb = (8.F * b.etot) / (b.hm * b.hm);
            }
            break;
        }
        case 3:
            if ((sample / 7) % 3 == 0) {
                b.hm = 0.F;
            }
            break;
        case 4:
            b.qb = static_cast<float>((sample / 7) % 2);
            break;
        default:
            break;
    }
    return b;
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
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);

    // Values to start the matrices with, drawn once: the C++ side is built
    // for debugging, and drawing every element every sample is slow.
    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    Matrices port_all;
    Matrices reference_all;
    const int samples = 600;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        c.isurf = 1 + sample % 8;
        c.ifrsrf = (sample / 8) % 2;
        m.swcomm4.testfl = (sample / 16) % 2 == 1;
        c.igen = (sample / 32) % 2 == 0 ? 3 : 4;
        const int iter = 1 + (sample / 64) % 3;
        m.swcomm4.iptst = 1 + (sample / 192) % m.swcomm4.nptst;

        for (int i = 1; i <= model::Swcomm3::msurf; ++i) {
            c.psurf(i) = uniform(rng, 0.F, 1.F);
        }
        c.psurf(1) = log_uniform(rng, 0.1F, 2.F);
        c.psurf(4) = uniform(rng, 0.2F, 1.F);
        const float pown = uniform(rng, 0.F, 1.F);
        c.psurf(5) = pown < 0.2F ? 4.F : uniform(rng, 0.F, 6.F);
        // The frequency dependence: SWAN's default power is 2 and its range
        // 0 to 1000 Hz.
        const float power = uniform(rng, 0.F, 1.F);
        c.psurf(16) = power < 0.25F ? 2.F : (power < 0.35F ? 0.F : uniform(rng, -2.F, 4.F));
        c.psurf(17) = uniform(rng, 0.F, 1.F) < 0.5F ? 0.F : uniform(rng, 0.F, fhigh);
        const float range = uniform(rng, 0.F, 1.F);
        c.psurf(18) = range < 0.4F   ? 1000.F
                      : range < 0.9F ? uniform(rng, c.psurf(17), 1.5F * fhigh)
                                     : uniform(rng, 0.F, c.psurf(17));
        // Above the moments' powers, or SwanIntgratSpc reports an error.
        c.pwtail(1) = (std::max(c.psurf(16), 0.F) + 1.F) + uniform(rng, 0.5F, 3.F);
        m.m_wcap.sigm_wam = log_uniform(rng, 0.2F, 10.F);

        const Breaking b = draw_breaking(rng, sample);
        const float smebrk = log_uniform(rng, 0.2F, 10.F);
        const float kmespc = log_uniform(rng, 1.E-3F, 1.F);
        differential::store(m);

        // The spectrum at KCGRD(1), among others SSURF must not read.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 1.E-5F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        const std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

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
        port.imatra.resize(spectrum);
        port.imatda.resize(spectrum);
        port.plwbrk.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        port.dissc0.resize(spectrum * model::Swcomm3::mdisp);
        port.dissc1.resize(spectrum * model::Swcomm3::mdisp);
        port.disbk.resize(1);
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array :
             {&port.imatra, &port.imatda, &port.plwbrk, &port.dissc0, &port.dissc1, &port.disbk}) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        Matrices reference = port;

        ssurf(m, io, b.etot, b.hm, b.qb, smebrk, b.kteta, kmespc, grid.spcsig.data(), ac2.data(),
              port.imatra.data(), port.imatda.data(), idcmin.data(), idcmax.data(),
              port.plwbrk.data(), isstop, port.dissc0.data(), port.dissc1.data(), port.disbk[0],
              iter);
        ssurf_(&b.etot, &b.hm, &b.qb, &smebrk, &b.kteta, &kmespc, grid.spcsig.data(), ac2.data(),
               reference.imatra.data(), reference.imatda.data(), idcmin.data(), idcmax.data(),
               reference.plwbrk.data(), &isstop, reference.dissc0.data(), reference.dissc1.data(),
               reference.disbk.data(), &iter);
        port.append_to(port_all);
        reference.append_to(reference_all);
    }
    EXPECT_EQ(differential::mismatches<float>(port_all.imatra, reference_all.imatra), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.imatda, reference_all.imatda), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.plwbrk, reference_all.plwbrk), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.dissc0, reference_all.dissc0), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.dissc1, reference_all.dissc1), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.disbk, reference_all.disbk), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Ssurf, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(10, 7, 0.05F, 0.6F);
    check_grid(3, 4, 0.05F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
