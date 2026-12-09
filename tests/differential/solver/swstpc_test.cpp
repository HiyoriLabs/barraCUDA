// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSTPC against the reference: four iterations from a fresh or an earlier
// state, in every combination of subdomain edges and two row ranges, with
// and without the QC scattering term (IQCM), with SWAN's default and with
// tighter stopping criteria. Points are dry or hold spectra that converge at
// different rates, stay empty, stay negative, turn negative every other
// iteration, or become infinite or NaN; one case is all dry.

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
#include "solver/swstpc.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void swstpc_(float* hsacc0, float* hsacc1, float* hsacc2, float* sacc0, float* sacc1,
                        float* sacc2, float* hsdifc, float* tmdifc, float* delhs, float* deltm,
                        const float* dep2, float* accur, const int* i1myc, const int* i2myc);

namespace barracuda::swan {
namespace {

constexpr int mdc = 6;
constexpr int msc = 5;
constexpr int mxc = 9;
constexpr int myc = 8;
constexpr int mcgrd = (mxc * myc) + 1;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};
constexpr float depmin = 0.05F;

// SWSTPC's ten arrays over the grid, port and reference alike.
struct State {
    std::vector<std::vector<float>> arrays =
        std::vector<std::vector<float>>(10, std::vector<float>(mcgrd));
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

TEST(Swstpc, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-3.F, 0.F);
    std::uniform_real_distribution<float> variation(-6.F, -1.F);
    const std::vector<Kind> kinds = {Kind::kEmpty, Kind::kNegative, Kind::kFlipping,
                                     Kind::kInfinite, Kind::kNan};

    std::vector<float> spcsig(msc);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.3F * std::pow(1.21F, static_cast<float>(is)) * (1.F + (0.01F * unit(rng)));
    }

    for (int edges = 0; edges < 16; ++edges) {
        for (const auto& [i1myc, i2myc] : {std::pair{1, myc}, std::pair{2, myc - 2}}) {
            for (const int iqcm : {0, 1}) {
                for (const bool defaults : {true, false}) {
                    // A fresh start, an earlier state, or an earlier state
                    // with every point dry.
                    for (int start = 0; start < 3; ++start) {
                        model::Modules m{};
                        auto& c3 = m.swcomm3;
                        c3.mdc = mdc;
                        c3.msc = msc;
                        c3.mcgrd = mcgrd;
                        c3.mxc = mxc;
                        c3.myc = myc;
                        c3.depmin = depmin;
                        c3.frintf = 0.1906204F;
                        c3.ddir = 1.0471976F;
                        c3.pi2 = 6.2831855F;
                        c3.iqcm = iqcm;
                        c3.pnums(1) = 0.01F;
                        c3.pnums(2) = defaults ? -1.F : 0.02F;
                        c3.pnums(3) = defaults ? 1000.F : 0.5F;
                        c3.pnums(15) = 0.005F;
                        c3.pnums(16) = defaults ? 1000.F : 0.005F;
                        m.m_parall.lmxf = (edges & 1) != 0;
                        m.m_parall.lmxl = (edges & 2) != 0;
                        m.m_parall.lmyf = (edges & 4) != 0;
                        m.m_parall.lmyl = (edges & 8) != 0;
                        m.m_parall.mxf = 1;
                        m.m_parall.myf = 1;
                        auto& g = m.m_genarr;
                        g.kgrpnt.allocate({mxc, myc});
                        g.ac2.allocate({mdc, msc, mcgrd});
                        g.spcsig.allocate({msc});
                        for (int is = 1; is <= msc; ++is) {
                            g.spcsig(is) = spcsig[static_cast<std::size_t>(is - 1)];
                        }
                        // Point 1 stands for the excluded points, as in SWAN.
                        for (int iy = 1; iy <= myc; ++iy) {
                            for (int ix = 1; ix <= mxc; ++ix) {
                                g.kgrpnt(ix, iy) = unit(rng) < 0.1F ? 1 : ((iy - 1) * mxc) + ix + 1;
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
                            kind[i] = unit(rng) < 0.7F
                                          ? Kind::kOrdinary
                                          : kinds[static_cast<std::size_t>(unit(rng) * 4.99F)];
                            change[i] = std::pow(10.F, variation(rng));
                            for (std::size_t b = 0; b < nbins; ++b) {
                                base[(i * nbins) + b] = unit(rng) * std::pow(10.F, decade(rng));
                            }
                        }

                        State port;
                        for (std::vector<float>& array : port.arrays) {
                            for (float& a : array) {
                                a = start == 0 ? 0.F : unit(rng);
                            }
                        }
                        // From earlier values, NaN heights and frequencies of
                        // the last two iterations at some points, which
                        // MAX(1.E-20,...) drops; not at points whose spectrum
                        // takes another NaN later.
                        if (start == 1) {
                            for (std::size_t i = 3; i < mcgrd; i += 7) {
                                if (kind[i] == Kind::kNan) {
                                    continue;
                                }
                                for (const std::size_t a : {1U, 2U, 4U, 5U}) {
                                    port.arrays[a][i] = differential::kNaN;
                                }
                            }
                        }
                        State ref = port;

                        const std::string scenario =
                            "edges " + std::to_string(edges) + " rows " + std::to_string(i1myc) +
                            ".." + std::to_string(i2myc) + " iqcm " + std::to_string(iqcm) +
                            " defaults " + std::to_string(static_cast<int>(defaults)) + " start " +
                            std::to_string(start);
                        for (int it = 0; it < 4; ++it) {
                            for (std::size_t i = 0; i < mcgrd; ++i) {
                                spectrum(rng, kind[i], it, change[i], &base[i * nbins],
                                         g.ac2.at(1, 1, static_cast<int>(i) + 1));
                            }
                            differential::store(m);
                            fortran::Io io;

                            float accur = -9.F;
                            float accur_ref = -9.F;
                            swstpc(m, io, port[0], port[1], port[2], port[3], port[4], port[5],
                                   port[6], port[7], port[8], port[9], dep2.data(), accur, i1myc,
                                   i2myc);
                            swstpc_(ref[0], ref[1], ref[2], ref[3], ref[4], ref[5], ref[6], ref[7],
                                    ref[8], ref[9], dep2.data(), &accur_ref, &i1myc, &i2myc);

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
                        }
                    }
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
