// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCAP against the reference, for each whitecapping formulation SWCAP
// defines (IWCAP 1 to 5 and 7), each with and without currents, the extra
// dissipation on them and the test-point output, and each of the totals that
// switch whitecapping off. Breaking ranges from none to saturated: HM is half
// to eight times HRMS, and the Battjes-Janssen and Komen coefficients each
// win in places. Spectra are JONSWAP, with the saturation's threshold drawn
// over two decades so that breaking is weighted in and out. The directions
// of a sweep may wrap around, be empty or overlap themselves, the matrices
// start with zeros of both signs, and some sweeps stop short of the highest
// frequency. Some samples zero Cds and SIGM_10 as -0, to make the rates -0.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/swcap.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void swcap_(const float* spcdir, const float* spcsig, const float* kwave,
                       const float* ac2, const int* idcmin, const int* idcmax, const int* isstop,
                       const float* etot, float* imatda, float* imatra, float* plwcap,
                       const float* cgo, const float* ufric, const float* cas, const float* dep2,
                       float* dissc1, float* dissc0);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// Nonzero, of either sign.
float signed_value(std::mt19937& rng, float lo, float hi) {
    const float value = log_uniform(rng, lo, hi);
    return uniform(rng, 0.F, 1.F) < 0.5F ? -value : value;
}

// What the matrices and dissipation hold before SWCAP adds to them.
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

// The arrays SWCAP adds to or sets.
struct Matrices {
    std::vector<float> imatda;
    std::vector<float> imatra;
    std::vector<float> plwcap;
    std::vector<float> dissc1;
    std::vector<float> dissc0;

    void append_to(Matrices& all) const {
        all.imatda.insert(all.imatda.end(), imatda.begin(), imatda.end());
        all.imatra.insert(all.imatra.end(), imatra.begin(), imatra.end());
        all.plwcap.insert(all.plwcap.end(), plwcap.begin(), plwcap.end());
        all.dissc1.insert(all.dissc1.end(), dissc1.begin(), dissc1.end());
        all.dissc0.insert(all.dissc0.end(), dissc0.begin(), dissc0.end());
    }
};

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
    const std::size_t columns = nmsc * model::Swcomm3::micmax;

    // Values to start the matrices with, drawn once: the C++ side is built
    // for debugging, and drawing every element every sample is slow.
    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    constexpr std::array<int, 6> formulations{1, 2, 3, 4, 5, 7};
    Matrices port_all;
    Matrices reference_all;
    const int samples = 600;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        model::MWcap& w = m.m_wcap;
        c.iwcap = formulations.at(static_cast<std::size_t>(sample % 6));
        c.icur = (sample / 6) % 2;
        c.iwccur = (sample / 12) % 2;
        m.swcomm4.testfl = (sample / 24) % 2 == 1;
        m.swcomm4.iptst = 1 + (sample / 48) % m.swcomm4.nptst;

        for (int i = 1; i <= model::Swcomm3::mwcap; ++i) {
            c.pwcap(i) = uniform(rng, 0.F, 1.F);
        }
        c.pwcap(1) = log_uniform(rng, 1.E-6F, 1.E-3F);
        c.pwcap(2) = log_uniform(rng, 1.E-3F, 1.E-2F);
        c.pwcap(5) = log_uniform(rng, 1.E-3F, 10.F);
        c.pwcap(7) = log_uniform(rng, 1.E-7F, 1.F);
        c.pwcap(9) = uniform(rng, 0.5F, 3.F);
        // SWAN's defaults for delta and the power of k are 0 or 1, and 1.
        const float delta = uniform(rng, 0.F, 1.5F);
        c.pwcap(10) = delta > 1.F ? static_cast<float>(sample % 2) : delta;
        c.pwcap(11) = uniform(rng, 0.F, 1.F) < 0.5F ? 1.F : uniform(rng, 0.5F, 2.F);
        c.pwcap(12) = log_uniform(rng, 1.E-4F, 1.E-2F);
        c.pwcap(14) = uniform(rng, 0.F, 2.F);

        float etot = log_uniform(rng, 1.E-6F, 6.F);
        w.km_wam = log_uniform(rng, 1.E-2F, 5.F);
        w.km01 = w.km_wam * uniform(rng, 0.7F, 1.3F);
        w.sigm_10 = log_uniform(rng, 0.2F, 10.F);
        w.sigm01 = log_uniform(rng, 0.2F, 10.F);
        w.etot2 = log_uniform(rng, 1.E-4F, 10.F);
        w.etot4 = log_uniform(rng, 0.1F, 200.F);
        w.actot = log_uniform(rng, 1.E-4F, 10.F);
        w.edrktot = log_uniform(rng, 1.E-4F, 10.F);
        c.pwcap(6) = (w.km01 * math::sqrt(8.F * etot)) * log_uniform(rng, 0.5F, 8.F);
        if (sample % 7 == 3) {
            const float off = (sample / 7) % 2 == 0 ? 0.F : -log_uniform(rng, 1.E-6F, 1.F);
            switch ((sample / 14) % 5) {
                case 0:
                    etot = off;
                    break;
                case 1:
                    w.etot2 = off;
                    break;
                case 2:
                    w.etot4 = off;
                    break;
                case 3:
                    w.actot = off;
                    break;
                default:
                    w.edrktot = off;
                    break;
            }
        }
        if (sample % 7 == 5) {
            // IWCAP 7's rate is then -0, which leaves the matrices' -0s for
            // the +0 of the opposing-current term without currents.
            c.pwcap(1) = -0.F;
            w.sigm_10 = -0.F;
        }
        const float ufric = uniform(rng, 0.F, 1.F) < 0.1F ? 0.F : log_uniform(rng, 0.01F, 3.F);
        differential::store(m);

        // The spectrum at KCGRD(1), among others SWCAP must not read.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.05F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        const std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        // Wave numbers and group velocities at the point, then other points'.
        const float depth = log_uniform(rng, 0.5F, 500.F);
        std::vector<float> kwave(columns);
        std::vector<float> cgo(columns);
        std::vector<float> n(nmsc);
        std::vector<float> nd(nmsc);
        kscip1(m, io, msc, grid.spcsig.data(), depth, kwave.data(), cgo.data(), n.data(),
               nd.data());
        for (std::size_t i = nmsc; i < columns; ++i) {
            kwave[i] = log_uniform(rng, 1.E-3F, 10.F);
            cgo[i] = log_uniform(rng, 0.1F, 20.F);
        }
        // Velocities in frequency at the point, never zero; other points'
        // are huge.
        std::vector<float> cas(spectrum * model::Swcomm3::micmax, 1.E3F);
        for (std::size_t i = 0; i < spectrum; ++i) {
            cas[i] = signed_value(rng, 1.E-4F, 1.F) * grid.spcsig[i / bins];
        }
        // A NaN propagation velocity in some samples with the current term,
        // which its MAX(...,0.) drops.
        if (sample % 24 >= 18 && sample % 5 == 1) {
            cas[spectrum / 2] = differential::kNaN;
        }
        const std::vector<float> dep2(static_cast<std::size_t>(mcgrd), depth);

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
        port.imatra.resize(spectrum);
        port.plwcap.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        port.dissc1.resize(spectrum * model::Swcomm3::mdisp);
        port.dissc0.resize(spectrum * model::Swcomm3::mdisp);
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array :
             {&port.imatda, &port.imatra, &port.plwcap, &port.dissc1, &port.dissc0}) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        Matrices reference = port;

        swcap(m, io, grid.spcdir.data(), grid.spcsig.data(), kwave.data(), ac2.data(),
              idcmin.data(), idcmax.data(), isstop, etot, port.imatda.data(), port.imatra.data(),
              port.plwcap.data(), cgo.data(), ufric, cas.data(), dep2.data(), port.dissc1.data(),
              port.dissc0.data());
        swcap_(grid.spcdir.data(), grid.spcsig.data(), kwave.data(), ac2.data(), idcmin.data(),
               idcmax.data(), &isstop, &etot, reference.imatda.data(), reference.imatra.data(),
               reference.plwcap.data(), cgo.data(), &ufric, cas.data(), dep2.data(),
               reference.dissc1.data(), reference.dissc0.data());
        port.append_to(port_all);
        reference.append_to(reference_all);
    }
    EXPECT_EQ(differential::mismatches<float>(port_all.imatda, reference_all.imatda), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.imatra, reference_all.imatra), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.plwcap, reference_all.plwcap), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.dissc1, reference_all.dissc1), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.dissc0, reference_all.dissc0), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Swcap, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(10, 7, 0.05F, 0.6F);
    check_grid(3, 4, 0.05F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
