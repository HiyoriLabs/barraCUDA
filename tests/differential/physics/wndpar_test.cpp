// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WNDPAR against the reference, with WINDP2 under it for IWIND 2: the wind
// input of the first- and second-generation models. The cases cover:
// - IWIND 1 and 2, the first iteration of a third-generation run, where the
//   limit's directional distribution changes, and later iterations;
// - winds from calm to 40 m/s, over depths from dry to 500 m, so that
//   the dimensionless depth is limited or not, and with calm water over a
//   dry point, where it is not a number; and winds at which the exponential
//   growth starts exactly at one of the frequencies;
// - spectra below and above the limit, with zeros and negative values,
//   and with no energy in the wind sector, where EDML is not a number;
// - SWAN's coefficients drawn around their defaults, with the threshold of
//   the exponential growth at zero in places;
// - ice, the test-point output, the test output of ITEST 110 with and
//   without TESTFL, and matrices that start with zeros of both signs;
// - wind sectors and sweeps that wrap around, are empty or overlap
//   themselves, and sweeps that stop short of the highest frequency.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/wndpar.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void wndpar_(const int* isstop, const int* idwmin, const int* idwmax, const int* idcmin,
                        const int* idcmax, const float* dep2, const float* wind10, float* genc0,
                        float* genc1, const float* thetaw, const float* ac2, const float* kwave,
                        float* imatra, float* imatda, const float* spcsig, const float* cgo,
                        float* alimw, int* groww, float* etotw, float* plwnds, float* plwndd,
                        const float* spcdir, const int* iter, const float* aiceloc);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

// What the matrices hold before WNDPAR adds to them.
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

// 0.7 times the peak frequency WNDPAR works out for a wind over a depth, in
// the same order: the frequency from which its exponential growth applies.
float growth_threshold(const model::Modules& m, float wind10, float depth) {
    const model::Swcomm3& c = m.swcomm3;
    const float twopi = 2.F * c.pi;
    const float dnd = std::min(50.F, (c.grav * depth) / (wind10 * wind10));
    const float sigpk = ((twopi * 0.13F) * c.grav) / wind10;
    return 0.7F * (sigpk / math::tanh(0.833F * math::pow(dnd, 0.375F)));
}

// A wind over the depth whose threshold is exactly SIGMA, found by bisection,
// as the threshold falls as the wind rises; zero if there is none near.
float wind_on_threshold(const model::Modules& m, float sigma, float depth) {
    float lo = 0.01F;
    float hi = 1000.F;
    for (int step = 0; step < 200 && std::nextafter(lo, hi) < hi; ++step) {
        const float mid = 0.5F * (lo + hi);
        if (growth_threshold(m, mid, depth) > sigma) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    for (int step = 0; step < 256; ++step) {
        for (const float wind : {lo, hi}) {
            if (growth_threshold(m, wind, depth) == sigma) {
                return wind;
            }
        }
        lo = std::nextafter(lo, 0.F);
        hi = std::nextafter(hi, 1.E30F);
    }
    return 0.F;
}

// The arrays WNDPAR adds to or sets, but GROWW.
struct Matrices {
    std::vector<float> genc0;
    std::vector<float> genc1;
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> alimw;
    std::vector<float> plwnds;
    std::vector<float> plwndd;
    std::vector<float> etotw;

    [[nodiscard]] std::vector<std::vector<float>*> arrays() {
        return {&genc0, &genc1, &imatra, &imatda, &alimw, &plwnds, &plwndd};
    }
    void append_to(Matrices& all) {
        std::vector<std::vector<float>*> to = all.arrays();
        std::vector<std::vector<float>*> from = arrays();
        to.push_back(&all.etotw);
        from.push_back(&etotw);
        for (std::size_t i = 0; i < to.size(); ++i) {
            to[i]->insert(to[i]->end(), from[i]->begin(), from[i]->end());
        }
    }
};

void check_grid(int msc, int mdc, float flow, float fhigh) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    const physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    m.swcomm4.nptst = 3;
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(46, "wndpar_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 46;
    m.ocpcomm4.prtest = 46;
    int printed = 0;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto nmsc = static_cast<std::size_t>(msc);
    const std::size_t spectrum = static_cast<std::size_t>(mdc) * nmsc;
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);
    const std::size_t columns = nmsc * model::Swcomm3::micmax;
    std::uniform_int_distribution<int> first(1 - mdc / 2, mdc);
    std::uniform_int_distribution<int> count(0, mdc + 2);

    // Values to start the matrices with, drawn once: the C++ side is built
    // for debugging, and drawing every element every sample is slow.
    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    Matrices port_all;
    Matrices reference_all;
    std::vector<int> port_groww;
    std::vector<int> reference_groww;
    const int samples = 600;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        c.iwind = 1 + sample % 2;
        c.igen = 1 + (sample / 2) % 3;
        const int iter = 1 + (sample / 6) % 2;
        m.swcomm4.testfl = (sample / 12) % 2 == 1;
        m.ocpcomm4.itest = sample % 20 == 13 ? 110 : 0;
        m.swcomm4.iptst = 1 + (sample / 24) % m.swcomm4.nptst;
        c.icewind = uniform(rng, 0.F, 1.F);
        const float aiceloc = uniform(rng, 0.F, 1.F) < 0.3F ? uniform(rng, 0.F, 1.F) : 0.F;

        c.pwind(1) = 188.F * log_uniform(rng, 0.5F, 2.F);
        c.pwind(2) = 0.59F * log_uniform(rng, 0.5F, 2.F);
        c.pwind(3) = sample % 9 == 4 ? 0.F : 0.12F * log_uniform(rng, 0.5F, 2.F);
        c.pwind(4) = 250.F * log_uniform(rng, 0.5F, 2.F);
        c.pwind(5) = 0.0023F * log_uniform(rng, 0.5F, 2.F);
        c.pwind(6) =
            (uniform(rng, 0.F, 1.F) < 0.5F ? -0.2233F : 0.2233F) * log_uniform(rng, 0.5F, 2.F);
        c.pwind(9) = 0.00125F * log_uniform(rng, 0.8F, 1.25F);
        c.pwind(10) = 0.0036F * log_uniform(rng, 0.5F, 2.F);
        c.pwind(11) = 0.0012F * log_uniform(rng, 0.5F, 2.F);
        c.pwtail(6) = uniform(rng, 0.05F, 0.5F);
        // In every 31st sample one input NaN in turn, each of which a MIN or
        // MAX keeps or drops by its order: the wind speed, PWIND(10) and
        // PWIND(5) (with IWIND 2, in the odd samples), PWIND(1), the depth
        // and the wind direction (with IGEN 3 in a first iteration).
        const int nan_input = sample % 31 == 30 ? (sample / 31) % 6 : -1;
        if (nan_input == 1) {
            c.pwind(10) = differential::kNaN;
        } else if (nan_input == 2) {
            c.pwind(1) = differential::kNaN;
        } else if (nan_input == 3) {
            c.pwind(5) = differential::kNaN;
        }
        differential::store(m);

        float wind10 = log_uniform(rng, 0.5F, 40.F);
        float depth = log_uniform(rng, 0.05F, 500.F);
        if (sample % 13 == 5) {
            wind10 = 0.F;
        }
        if (sample % 11 == 3 || sample % 26 == 5) {
            depth = 0.F;
        }
        // Now and then the wind at which the exponential growth starts
        // exactly at one of the frequencies, which has no action, so that
        // the wind sea grows there in every direction.
        int threshold = 0;
        if (sample % 10 == 7) {
            threshold = std::uniform_int_distribution<int>(1, msc)(rng);
            depth = std::max(depth, 0.1F);
            const float wind =
                wind_on_threshold(m, grid.spcsig[static_cast<std::size_t>(threshold - 1)], depth);
            wind10 = wind > 0.F ? wind : wind10;
        }
        const float drawn = uniform(rng, -c.pi, 3.F * c.pi);
        const float thetaw = nan_input == 5 ? differential::kNaN : drawn;
        if (nan_input == 0) {
            wind10 = differential::kNaN;
        }

        // The spectrum at KCGRD(1), among others WNDPAR must not read.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.01F, 10.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        if (sample % 4 == 1) {
            for (float& value : point) {
                const float u = uniform(rng, 0.F, 1.F);
                if (u < 0.1F) {
                    value = 0.F;
                } else if (u < 0.15F) {
                    value = -value;
                }
            }
        }
        if (sample % 17 == 8) {
            std::fill(point.begin(), point.end(), 0.F);
        }
        if (threshold > 0) {
            std::fill_n(point.begin() + static_cast<std::ptrdiff_t>(threshold - 1) * mdc, mdc, 0.F);
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        // Wave numbers and group velocities at the point, then other points'.
        std::vector<float> kwave(columns);
        std::vector<float> cgo(columns);
        std::vector<float> n(nmsc);
        std::vector<float> nd(nmsc);
        kscip1(m, io, msc, grid.spcsig.data(), std::max(depth, 0.05F), kwave.data(), cgo.data(),
               n.data(), nd.data());
        for (std::size_t i = nmsc; i < columns; ++i) {
            kwave[i] = log_uniform(rng, 1.E-3F, 10.F);
            cgo[i] = log_uniform(rng, 0.1F, 20.F);
        }
        std::vector<float> dep2(static_cast<std::size_t>(mcgrd));
        for (float& value : dep2) {
            value = log_uniform(rng, 1.F, 100.F);
        }
        dep2[k1] = nan_input == 4 ? differential::kNaN : depth;

        int idwmin = first(rng);
        int idwmax = idwmin + count(rng) - 1;
        if (sample % 7 == 2) {
            // No direction in the sector.
            idwmax = idwmin - 1;
        }
        std::vector<int> idcmin(nmsc);
        std::vector<int> idcmax(nmsc);
        for (std::size_t is = 0; is < nmsc; ++is) {
            idcmin[is] = first(rng);
            idcmax[is] = idcmin[is] + count(rng) - 1;
        }
        if (threshold > 0) {
            idwmin = 1;
            idwmax = mdc;
            idcmin[static_cast<std::size_t>(threshold - 1)] = 1;
            idcmax[static_cast<std::size_t>(threshold - 1)] = mdc;
        }
        const int isstop =
            sample % 5 == 0 ? std::uniform_int_distribution<int>(0, msc - 1)(rng) : msc;

        Matrices port;
        port.genc0.resize(spectrum);
        port.genc1.resize(spectrum);
        port.imatra.resize(spectrum);
        port.imatda.resize(spectrum);
        port.alimw.resize(spectrum);
        port.plwnds.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        port.plwndd.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        port.etotw.assign(1, -1.F);
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array : port.arrays()) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        Matrices reference = port;
        physics_test::Logicals groww(spectrum);
        for (std::size_t i = 0; i < spectrum; ++i) {
            groww.set(i, i % 3 == 0);
        }

        wndpar(m, io, isstop, idwmin, idwmax, idcmin.data(), idcmax.data(), dep2.data(), wind10,
               port.genc0.data(), port.genc1.data(), thetaw, ac2.data(), kwave.data(),
               port.imatra.data(), port.imatda.data(), grid.spcsig.data(), cgo.data(),
               port.alimw.data(), groww.port(), port.etotw[0], port.plwnds.data(),
               port.plwndd.data(), grid.spcdir.data(), iter, aiceloc);
        wndpar_(&isstop, &idwmin, &idwmax, idcmin.data(), idcmax.data(), dep2.data(), &wind10,
                reference.genc0.data(), reference.genc1.data(), &thetaw, ac2.data(), kwave.data(),
                reference.imatra.data(), reference.imatda.data(), grid.spcsig.data(), cgo.data(),
                reference.alimw.data(), groww.reference(), reference.etotw.data(),
                reference.plwnds.data(), reference.plwndd.data(), grid.spcdir.data(), &iter,
                &aiceloc);
        port.append_to(port_all);
        reference.append_to(reference_all);
        const std::vector<int> port_values = groww.port_values();
        port_groww.insert(port_groww.end(), port_values.begin(), port_values.end());
        reference_groww.insert(reference_groww.end(), groww.reference_values().begin(),
                               groww.reference_values().end());
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << sample;
        printed += port_text.empty() ? 0 : 1;
    }
    EXPECT_EQ(differential::mismatches<float>(port_all.genc0, reference_all.genc0), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.genc1, reference_all.genc1), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.imatra, reference_all.imatra), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.imatda, reference_all.imatda), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.alimw, reference_all.alimw), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.plwnds, reference_all.plwnds), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.plwndd, reference_all.plwndd), "");
    EXPECT_EQ(differential::mismatches<float>(port_all.etotw, reference_all.etotw), "");
    EXPECT_EQ(differential::mismatches<int>(port_groww, reference_groww), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
    EXPECT_GT(printed, 0);
}

TEST(Wndpar, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F);
    check_grid(10, 7, 0.05F, 0.6F);
    check_grid(3, 4, 0.05F, 0.5F);
}

}  // namespace
}  // namespace barracuda::swan
