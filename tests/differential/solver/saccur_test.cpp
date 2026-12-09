// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SACCUR against the reference: four iterations from a fresh or an earlier
// state, in every combination of subdomain edges and two row ranges, with
// SWAN's default stopping criteria and with random ones from 1E-5 to 1, and
// test points that lie off the grid, or on it with the trace and the test
// output of TESTFL at ITEST 30. Points are dry or hold spectra that
// converge at different rates, stay empty, stay negative, turn negative
// every other iteration, become NaN or, in half the cases, become infinite;
// one case is all dry.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/saccur.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void saccur_(const float* dep2, const int* kgrpnt, const int* xytst, const float* ac2,
                        const float* spcsig, float* accur, float* hsacc1, float* hsacc2,
                        float* sacc1, float* sacc2, float* delhs, float* deltm, const int* i1myc,
                        const int* i2myc);

namespace barracuda::swan {
namespace {

constexpr int mdc = 6;
constexpr int msc = 5;
constexpr int mxc = 9;
constexpr int myc = 8;
constexpr int mcgrd = (mxc * myc) + 1;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};
constexpr float depmin = 0.05F;

// SACCUR's six arrays over the grid, port and reference alike.
struct State {
    std::vector<std::vector<float>> arrays =
        std::vector<std::vector<float>>(6, std::vector<float>(mcgrd));
    float* operator[](std::size_t i) { return arrays[i].data(); }
};

// How a point's spectrum behaves over the iterations.
enum class Kind : std::uint8_t { kOrdinary, kEmpty, kNegative, kFlipping, kInfinite, kNan };

// The point's spectrum at iteration it: base varied by a relative amount
// that halves each iteration.
void spectrum(std::mt19937& rng, Kind kind, int it, float variation, const float* base,
              float* ac2) {
    std::uniform_real_distribution<float> noise(-1.F, 1.F);
    const float scale = variation * std::ldexp(1.F, -it);
    for (std::size_t i = 0; i < nbins; ++i) {
        ac2[i] = base[i] * (1.F + (scale * noise(rng)));
    }
    if (kind == Kind::kEmpty) {
        for (std::size_t i = 0; i < nbins; ++i) {
            ac2[i] = 0.F;
        }
    } else if (kind == Kind::kNegative || (kind == Kind::kFlipping && it % 2 == 1)) {
        for (std::size_t i = 0; i < nbins; ++i) {
            ac2[i] = -ac2[i];
        }
    } else if (kind == Kind::kInfinite && it >= 1) {
        ac2[4] = std::numeric_limits<float>::infinity();
    } else if (kind == Kind::kNan && it == 2) {
        ac2[9] = std::numeric_limits<float>::quiet_NaN();
    }
}

TEST(Saccur, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-3.F, 0.F);
    std::uniform_real_distribution<float> variation(-6.F, 0.F);
    std::uniform_real_distribution<float> criterion(-5.F, 0.F);
    const std::vector<Kind> kinds = {Kind::kEmpty, Kind::kNegative, Kind::kFlipping,
                                     Kind::kInfinite, Kind::kNan};
    const std::vector<Kind> finite = {Kind::kEmpty, Kind::kNegative, Kind::kFlipping, Kind::kNan};

    std::vector<float> spcsig(msc);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.3F * std::pow(1.21F, static_cast<float>(is)) * (1.F + (0.01F * unit(rng)));
    }
    // Test points off the grid, so that none writes test output. The first
    // matches in x only. Then two on the grid.
    const std::vector<int> off = {1, 0, mxc + 1, myc};
    const std::vector<int> on = {2, 3, mxc, 1};
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(49, "saccur_test", "matches");
    int printed = 0;

    for (int edges = 0; edges < 16; ++edges) {
        for (const auto& [i1myc, i2myc] : {std::pair{1, myc}, std::pair{2, myc - 2}}) {
            for (const bool defaults : {true, false}) {
                // An infinite spectrum makes the mean wave height infinite,
                // so only the scenarios without one test its use.
                for (const bool infinite : {true, false}) {
                    const std::vector<Kind>& pool = infinite ? kinds : finite;
                    // A fresh start, an earlier state, or an earlier state with
                    // every point dry.
                    for (int start = 0; start < 3; ++start) {
                        model::Modules m{};
                        auto& c3 = m.swcomm3;
                        const bool verbose = edges == 15 && !infinite && start == 1;
                        const std::vector<int>& xytst = verbose ? on : off;
                        m.ocpcomm4.printf = 49;
                        m.ocpcomm4.prtest = 49;
                        m.ocpcomm4.screen = 49;
                        m.ocpcomm4.itest = verbose ? 30 : 0;
                        m.ocpcomm4.ltrace = verbose;
                        m.ocpcomm4.itrace = verbose ? 3 : 0;
                        m.swcomm4.testfl = verbose;
                        c3.mdc = mdc;
                        c3.msc = msc;
                        c3.mcgrd = mcgrd;
                        c3.mxc = mxc;
                        c3.myc = myc;
                        c3.depmin = depmin;
                        c3.frintf = 0.1906204F;
                        c3.ddir = 1.0471976F;
                        c3.pi2 = 6.2831855F;
                        c3.pnums(1) = defaults ? 0.02F : std::pow(10.F, criterion(rng));
                        c3.pnums(15) = defaults ? 0.02F : std::pow(10.F, criterion(rng));
                        c3.pnums(16) = defaults ? 0.02F : std::pow(10.F, criterion(rng));
                        m.swcomm4.nptst = 2;
                        m.m_parall.lmxf = (edges & 1) != 0;
                        m.m_parall.lmxl = (edges & 2) != 0;
                        m.m_parall.lmyf = (edges & 4) != 0;
                        m.m_parall.lmyl = (edges & 8) != 0;
                        m.m_parall.mxf = 1;
                        m.m_parall.myf = 1;

                        // Point 1 stands for the excluded points, as in SWAN.
                        std::vector<int> kgrpnt(std::size_t{mxc} * std::size_t{myc});
                        for (int iy = 1; iy <= myc; ++iy) {
                            for (int ix = 1; ix <= mxc; ++ix) {
                                kgrpnt[static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1)] =
                                    unit(rng) < 0.1F ? 1 : ((iy - 1) * mxc) + ix + 1;
                            }
                        }
                        std::vector<float> dep2(mcgrd);
                        std::vector<Kind> kind(mcgrd);
                        std::vector<float> change(mcgrd);
                        std::vector<float> base(nbins * std::size_t{mcgrd});
                        for (std::size_t i = 0; i < mcgrd; ++i) {
                            const float u = unit(rng);
                            dep2[i] = start == 2 ? (u < 0.5F ? depmin : -1.F)
                                                 : (u < 0.1F ? depmin : 10.F * u);
                            kind[i] =
                                unit(rng) < 0.7F
                                    ? Kind::kOrdinary
                                    : pool[static_cast<std::size_t>(
                                          unit(rng) * (static_cast<float>(pool.size()) - 0.01F))];
                            change[i] = std::pow(10.F, variation(rng));
                            for (std::size_t b = 0; b < nbins; ++b) {
                                base[(i * nbins) + b] = unit(rng) * std::pow(10.F, decade(rng));
                            }
                        }
                        std::vector<float> ac2(nbins * std::size_t{mcgrd});

                        State port;
                        for (std::vector<float>& array : port.arrays) {
                            for (float& a : array) {
                                a = start == 0 ? 0.F : unit(rng);
                            }
                        }
                        // From earlier values, NaN heights and frequencies at
                        // some points, which MAX(1.E-20,HSACC2(INDX)) and
                        // MAX(1.E-20,SACC2(INDX)) drop; not at points whose
                        // spectrum takes another NaN later.
                        if (start == 1) {
                            for (std::size_t i = 3; i < mcgrd; i += 7) {
                                if (kind[i] == Kind::kNan) {
                                    continue;
                                }
                                port.arrays[1][i] = differential::kNaN;
                                port.arrays[3][i] = differential::kNaN;
                            }
                        }
                        State ref = port;

                        const std::string scenario =
                            "edges " + std::to_string(edges) + " rows " + std::to_string(i1myc) +
                            ".." + std::to_string(i2myc) + " defaults " +
                            std::to_string(static_cast<int>(defaults)) + " infinite " +
                            std::to_string(static_cast<int>(infinite)) + " start " +
                            std::to_string(start);
                        for (int it = 0; it < 4; ++it) {
                            for (std::size_t i = 0; i < mcgrd; ++i) {
                                spectrum(rng, kind[i], it, change[i], &base[i * nbins],
                                         &ac2[i * nbins]);
                            }
                            differential::store(m);
                            fortran::Io& io = print.io();

                            float accur = -9.F;
                            float accur_ref = -9.F;
                            saccur(m, io, dep2.data(), kgrpnt.data(), xytst.data(), ac2.data(),
                                   spcsig.data(), accur, port[0], port[1], port[2], port[3],
                                   port[4], port[5], i1myc, i2myc);
                            saccur_(dep2.data(), kgrpnt.data(), xytst.data(), ac2.data(),
                                    spcsig.data(), &accur_ref, ref[0], ref[1], ref[2], ref[3],
                                    ref[4], ref[5], &i1myc, &i2myc);

                            const std::string name = scenario + " iteration " + std::to_string(it);
                            for (std::size_t a = 0; a < port.arrays.size(); ++a) {
                                EXPECT_EQ(
                                    differential::mismatches<float>(port.arrays[a], ref.arrays[a]),
                                    "")
                                    << name << " array " << a;
                            }
                            EXPECT_EQ(differential::mismatches<float>(std::span(&accur, 1),
                                                                      std::span(&accur_ref, 1)),
                                      "")
                                << name;

                            model::Modules after{};
                            differential::load(after);
                            EXPECT_TRUE(differential::differences(m, after).empty()) << name;
                            const auto [port_text, reference_text] = print.appended();
                            EXPECT_EQ(port_text, reference_text) << name;
                            printed += port_text.empty() ? 0 : 1;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(printed, 16);
}

}  // namespace
}  // namespace barracuda::swan
