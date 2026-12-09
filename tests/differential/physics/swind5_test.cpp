// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND5 against the reference: Snyder's wind input of the third-generation
// model, with Komen's and Janssen's coefficients (IWCAP 7 and the others).
// Friction velocities range from zero to 3 m/s over the whole spectrum, so
// that the input is cut to zero in and against the wind, or are not a number,
// which the cut also turns into zero; and wind sectors
// leave out directions at random. The cases also cover ice, the test-point
// output, matrices that start with zeros of both signs and negative action
// densities. The directions of a sweep may wrap around, be empty or overlap
// themselves, and some sweeps stop short of the highest frequency.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "physics/swind5.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swind5_(const float* spcsig, const float* thetaw, const int* isstop,
                        const float* ufric, const float* kwave, float* imatra, const int* idcmin,
                        const int* idcmax, const float* ac2, const int* anywnd, float* plwnds,
                        const float* spcdir, float* genc0, const float* aiceloc);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// What the matrices hold before SWIND5 adds to them.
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

// The arrays SWIND5 adds to.
struct Matrices {
    std::vector<float> imatra;
    std::vector<float> plwnds;
    std::vector<float> genc0;

    void append_to(Matrices& all) const {
        all.imatra.insert(all.imatra.end(), imatra.begin(), imatra.end());
        all.plwnds.insert(all.plwnds.end(), plwnds.begin(), plwnds.end());
        all.genc0.insert(all.genc0.end(), genc0.begin(), genc0.end());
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
    std::uniform_int_distribution<int> first(1 - mdc / 2, mdc);
    std::uniform_int_distribution<int> count(0, mdc + 2);

    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    Matrices port_all;
    Matrices reference_all;
    const int samples = 600;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        c.iwcap = sample % 2 == 0 ? 7 : 1 + (sample / 2) % 8;
        m.swcomm4.testfl = (sample / 4) % 2 == 1;
        m.swcomm4.iptst = 1 + (sample / 8) % m.swcomm4.nptst;
        c.icewind = uniform(rng, 0.F, 1.F);
        const float aiceloc = uniform(rng, 0.F, 1.F) < 0.3F ? uniform(rng, 0.F, 1.F) : 0.F;
        differential::store(m);

        const float thetaw = uniform(rng, -c.pi, 3.F * c.pi);
        float ufric = sample % 23 == 7 ? 0.F : log_uniform(rng, 0.01F, 3.F);
        if (sample % 23 == 15) {
            ufric = std::numeric_limits<float>::quiet_NaN();
        }

        // The spectrum at KCGRD(1), among others SWIND5 must not read.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.05F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        for (float& value : point) {
            const float u = uniform(rng, 0.F, 1.F);
            if (u < 0.05F) {
                value = 0.F;
            } else if (u < 0.15F) {
                value = -value;
            }
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        const float depth = log_uniform(rng, 0.5F, 500.F);
        std::vector<float> kwave(columns);
        std::vector<float> cgo(nmsc);
        std::vector<float> n(nmsc);
        std::vector<float> nd(nmsc);
        kscip1(m, io, msc, grid.spcsig.data(), depth, kwave.data(), cgo.data(), n.data(),
               nd.data());
        for (std::size_t i = nmsc; i < columns; ++i) {
            kwave[i] = log_uniform(rng, 1.E-3F, 10.F);
        }

        physics_test::Logicals anywnd(bins);
        const float share = uniform(rng, 0.F, 1.F);
        for (std::size_t id = 0; id < bins; ++id) {
            anywnd.set(id, uniform(rng, 0.F, 1.F) < share);
        }
        std::vector<int> idcmin(nmsc);
        std::vector<int> idcmax(nmsc);
        for (std::size_t is = 0; is < nmsc; ++is) {
            idcmin[is] = first(rng);
            idcmax[is] = idcmin[is] + count(rng) - 1;
        }
        const int isstop =
            sample % 5 == 0 ? std::uniform_int_distribution<int>(0, msc - 1)(rng) : msc;

        Matrices port;
        port.imatra.resize(spectrum);
        port.plwnds.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        port.genc0.resize(spectrum);
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array : {&port.imatra, &port.plwnds, &port.genc0}) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        Matrices reference = port;

        swind5(m, io, grid.spcsig.data(), thetaw, isstop, ufric, kwave.data(), port.imatra.data(),
               idcmin.data(), idcmax.data(), ac2.data(), anywnd.port(), port.plwnds.data(),
               grid.spcdir.data(), port.genc0.data(), aiceloc);
        swind5_(grid.spcsig.data(), &thetaw, &isstop, &ufric, kwave.data(), reference.imatra.data(),
                idcmin.data(), idcmax.data(), ac2.data(), anywnd.reference(),
                reference.plwnds.data(), grid.spcdir.data(), reference.genc0.data(), &aiceloc);
        port.append_to(port_all);
        reference.append_to(reference_all);
    }
    EXPECT_EQ(differential::mismatches<float>(port_all.imatra, reference_all.imatra), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.plwnds, reference_all.plwnds), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.genc0, reference_all.genc0), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Swind5, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(10, 7, 0.05F, 0.6F);
    check_grid(3, 4, 0.05F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
