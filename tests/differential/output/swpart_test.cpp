// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWPART and the routines of module SWPARTMD against the reference:
// - PTSORT, the bins in order of their levels, for random levels and a
//   single one;
// - PTNGHB, the neighbours of each bin, for one, two and many frequencies
//   and directions, made again only when MSC or MDC changes;
// - PT_FLD, the watershed of random spectra's levels, with plateaus;
// - PTMEAN, the parameters of random partitions, with winds whose component
//   outruns the waves at none or some of the frequencies, partitions too
//   weak to count, and more partitions than XP holds, which it reports;
// - SWPART, on spectra of one to five peaks with noise, with and without
//   wind sea, a flat spectrum, and too small an XP;
// with the trace. SWPART's neighbours (MK, MTH and NEIGH) are compared with
// the rest of the module state, and PRINT with the files.
//
// PTMEAN reads SPCSIG(0), outside the array, when a wind component outruns
// the waves at the lowest frequency; the winds here stay below that.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "output/swpart.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

// gfortran's names for the module procedures.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" {
void __swpartmd_MOD_swpart(const float* spec, const float* uabs, const float* udir,
                           const float* depth, const float* wn, const float* spcsig,
                           const float* spcdir, int* np, float* xp, const int* dimxp);
void __swpartmd_MOD_ptsort(const int* imi, int* ind, const int* ihmax);
void __swpartmd_MOD_ptnghb();
void __swpartmd_MOD_pt_fld(const int* imi, const int* ind, int* imo, const float* zp, int* npart);
void __swpartmd_MOD_ptmean(const int* npi, const int* imo, const float* zp, const float* depth,
                           const float* uabs, const float* udir, const float* wn,
                           const float* spcsig, const float* spcdir, int* npo, float* xp,
                           const int* dimxp, int* pmap);
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

namespace barracuda::swan {
namespace {

constexpr float kTwoPi = 2.F * std::numbers::pi_v<float>;

// SWAN's spectral grid: MSC frequencies from 0.04 Hz to 1 Hz on its
// logarithmic grid, and MDC directions over the circle.
struct Grid {
    int msc = 0;
    int mdc = 0;
    float frintf = 0.F;
    float ddir = 0.F;
    std::vector<float> spcsig;
    std::vector<float> spcdir;
    // Deep-water wave numbers.
    std::vector<float> wn;
};

Grid make_grid(int msc, int mdc) {
    Grid g;
    g.msc = msc;
    g.mdc = mdc;
    g.frintf = std::pow(1.F / 0.04F, 1.F / static_cast<float>(msc - 1)) - 1.F;
    g.ddir = kTwoPi / static_cast<float>(mdc);
    for (int is = 0; is < msc; ++is) {
        const float sigma = kTwoPi * 0.04F * std::pow(1.F + g.frintf, static_cast<float>(is));
        g.spcsig.push_back(sigma);
        g.wn.push_back(sigma * sigma / 9.81F);
    }
    g.spcdir.assign(static_cast<std::size_t>(mdc) * 6, 0.F);
    for (int id = 0; id < mdc; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * g.ddir;
        const auto at = [&](int k) {
            return static_cast<std::size_t>(id) +
                   (static_cast<std::size_t>(k) * static_cast<std::size_t>(mdc));
        };
        g.spcdir[at(0)] = theta;
        g.spcdir[at(1)] = std::cos(theta);
        g.spcdir[at(2)] = std::sin(theta);
        g.spcdir[at(3)] = std::cos(theta) * std::cos(theta);
        g.spcdir[at(4)] = std::sin(theta) * std::cos(theta);
        g.spcdir[at(5)] = std::sin(theta) * std::sin(theta);
    }
    return g;
}

// A spectrum (MSC, MDC) of the given number of peaks, each at a random
// frequency and direction with a random spread, plus noise.
std::vector<float> spectrum(const Grid& g, int peaks, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> spec(static_cast<std::size_t>(g.msc) * static_cast<std::size_t>(g.mdc));
    for (int peak = 0; peak < peaks; ++peak) {
        const float fp = 0.05F + (0.35F * unit(rng));
        const float width = fp * (0.08F + (0.15F * unit(rng)));
        const float thetap = kTwoPi * unit(rng);
        const float power = 2.F + (12.F * unit(rng));
        const float height = 0.05F + unit(rng);
        for (int id = 0; id < g.mdc; ++id) {
            const float theta = (static_cast<float>(id) + 0.5F) * g.ddir;
            const float spread = std::pow(std::abs(std::cos((theta - thetap) / 2.F)), power);
            for (int is = 0; is < g.msc; ++is) {
                const float f = g.spcsig[static_cast<std::size_t>(is)] / kTwoPi;
                const float shape = std::exp(-((f - fp) * (f - fp)) / (2.F * width * width));
                spec[static_cast<std::size_t>(is) +
                     (static_cast<std::size_t>(id) * static_cast<std::size_t>(g.msc))] +=
                    height * shape * spread;
            }
        }
    }
    for (float& e : spec) {
        e += 1.E-4F * unit(rng);
    }
    return spec;
}

// The module state both sides start from, with SWINIT's OUTPAR(3), 1.
model::Modules state(const Grid& g, bool trace) {
    model::Modules m = differential::sides::swan_defaults();
    auto& c3 = m.swcomm3;
    c3.msc = g.msc;
    c3.mdc = g.mdc;
    c3.frintf = g.frintf;
    c3.ddir = g.ddir;
    c3.pi2 = kTwoPi;
    c3.degrad = std::numbers::pi_v<float> / 180.F;
    m.ocpcomm4.ltrace = trace;
    m.ocpcomm4.itrace = trace ? 9 : 0;
    return m;
}

struct SwpartCase {
    int msc = 30;
    int mdc = 36;
    int peaks = 3;
    float uabs = 12.F;
    float udir = 40.F;
    // DIMXP, from MSC and MDC as SWOEXA gives it if 0.
    int dimxp = 0;
    bool flat = false;
    bool trace = false;
    int calls = 1;
};

std::string compare_swpart(const std::string& name, const SwpartCase& c, std::mt19937& rng) {
    const Grid g = make_grid(c.msc, c.mdc);
    std::vector<std::vector<float>> spectra(static_cast<std::size_t>(c.calls));
    for (auto& spec : spectra) {
        spec = c.flat ? std::vector<float>(
                            static_cast<std::size_t>(c.msc) * static_cast<std::size_t>(c.mdc), 0.3F)
                      : spectrum(g, c.peaks, rng);
    }
    const int dimxp = c.dimxp > 0 ? c.dimxp : ((c.msc + 1) / 2) * ((c.mdc - 1) / 2);
    const auto xp_size = 7 * static_cast<std::size_t>(dimxp + 1);
    std::vector<float> xp_ref(xp_size, -7.F);
    std::vector<float> xp_port(xp_size, -7.F);
    std::vector<int> np_ref(spectra.size(), -3);
    std::vector<int> np_port(spectra.size(), -3);
    const float depth = 30.F;
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    differential::sides::Case sides;
    sides.setup = [&] { m = state(g, c.trace); };
    sides.reference = [&] {
        differential::store(m);
        for (std::size_t call = 0; call < spectra.size(); ++call) {
            __swpartmd_MOD_swpart(spectra[call].data(), &c.uabs, &c.udir, &depth, g.wn.data(),
                                  g.spcsig.data(), g.spcdir.data(), &np_ref[call], xp_ref.data(),
                                  &dimxp);
        }
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t call = 0; call < spectra.size(); ++call) {
            swpart(port_after, io, spectra[call].data(), c.uabs, c.udir, depth, g.wn.data(),
                   g.spcsig.data(), g.spcdir.data(), np_port[call], xp_port.data(), dimxp);
        }
    };
    sides.differences = [&] {
        std::string text = differential::mismatches<int>(np_port, np_ref);
        text += differential::mismatches<float>(xp_port, xp_ref);
        return text + differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(Swpart, MatchesReference) {
    std::mt19937 rng(64);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<std::pair<std::string, SwpartCase>> cases = {
        {"three peaks", {.trace = true}},
        {"one peak", {.peaks = 1, .uabs = 0.F}},
        {"two peaks, light wind", {.msc = 24, .mdc = 24, .peaks = 2, .uabs = 0.5F, .udir = 200.F}},
        {"five peaks, strong wind",
         {.msc = 36, .mdc = 36, .peaks = 5, .uabs = 19.F, .udir = 300.F}},
        {"four peaks, three calls",
         {.msc = 20, .mdc = 18, .peaks = 4, .uabs = 8.F, .udir = 135.F, .calls = 3}},
        {"flat", {.flat = true}},
        {"small XP", {.peaks = 5, .uabs = 15.F, .dimxp = 2}},
    };
    for (const auto& [name, c] : cases) {
        EXPECT_EQ(compare_swpart(name, c, rng), "") << name;
    }
    // Each spectrum in turn, so that the sizes and the calls vary.
    for (int trial = 0; trial < 12; ++trial) {
        std::uniform_int_distribution<int> sizes(8, 40);
        std::uniform_int_distribution<int> peaks(1, 6);
        std::uniform_real_distribution<float> wind(0.F, 20.F);
        std::uniform_real_distribution<float> direction(0.F, 360.F);
        const SwpartCase c{.msc = sizes(rng),
                           .mdc = sizes(rng),
                           .peaks = peaks(rng),
                           .uabs = wind(rng),
                           .udir = direction(rng),
                           .calls = 2};
        EXPECT_EQ(compare_swpart("trial " + std::to_string(trial), c, rng), "") << trial;
    }
}

// The routines one at a time, on the same state.
std::string compare_routine(const std::string& name, const Grid& g, bool trace,
                            const std::function<void()>& reference,
                            const std::function<void(model::Modules&, fortran::Io&)>& port,
                            const std::function<std::string()>& results) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    differential::sides::Case sides;
    sides.setup = [&] { m = state(g, trace); };
    sides.reference = [&] {
        differential::store(m);
        reference();
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        port_after = m;
        port(port_after, io);
    };
    sides.differences = [&] {
        return results() +
               differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(Swpart, PtsortMatchesReference) {
    std::mt19937 rng(3);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const auto& [msc, mdc, ihmax] : std::vector<std::array<int, 3>>{
             {30, 36, 100}, {7, 5, 3}, {1, 1, 1}, {12, 9, 1}, {25, 2, 100}}) {
        const Grid g = make_grid(std::max(msc, 2), mdc);
        std::uniform_int_distribution<int> level(1, ihmax);
        std::vector<int> imi(static_cast<std::size_t>(msc * mdc));
        for (int& v : imi) {
            v = level(rng);
        }
        std::vector<int> ind_ref(imi.size(), 0);
        std::vector<int> ind_port(imi.size(), 0);
        Grid sized = g;
        sized.msc = msc;
        const std::string name = std::to_string(msc) + "x" + std::to_string(mdc);
        EXPECT_EQ(compare_routine(
                      name, sized, false,
                      [&] { __swpartmd_MOD_ptsort(imi.data(), ind_ref.data(), &ihmax); },
                      [&](model::Modules& m, fortran::Io&) {
                          ptsort(m, imi.data(), ind_port.data(), ihmax);
                      },
                      [&] { return differential::mismatches<int>(ind_port, ind_ref); }),
                  "")
            << name;
    }
}

TEST(Swpart, PtnghbMatchesReference) {
    for (const auto& [msc, mdc] :
         std::vector<std::array<int, 2>>{{30, 36}, {2, 2}, {1, 7}, {6, 1}, {1, 1}, {3, 2}}) {
        Grid g = make_grid(std::max(msc, 2), mdc);
        g.msc = msc;
        const std::string name = std::to_string(msc) + "x" + std::to_string(mdc);
        // Twice, which makes them once, then for other sizes, which makes
        // them again.
        const int msc2 = msc + 3;
        const int mdc2 = mdc + 1;
        EXPECT_EQ(compare_routine(
                      name, g, true,
                      [&] {
                          __swpartmd_MOD_ptnghb();
                          __swpartmd_MOD_ptnghb();
                          model::Modules resized{};
                          differential::load(resized);
                          resized.swcomm3.msc = msc2;
                          resized.swcomm3.mdc = mdc2;
                          differential::store(resized);
                          __swpartmd_MOD_ptnghb();
                      },
                      [&](model::Modules& m, fortran::Io& io) {
                          ptnghb(m, io);
                          ptnghb(m, io);
                          m.swcomm3.msc = msc2;
                          m.swcomm3.mdc = mdc2;
                          ptnghb(m, io);
                      },
                      [] { return std::string(); }),
                  "")
            << name;
    }
}

// The levels of zp as SWPART makes them, and the bins in order of them.
void levels(const std::vector<float>& zp, std::vector<int>& imi, std::vector<int>& ind) {
    const float zmin = *std::min_element(zp.begin(), zp.end());
    const float zmax = *std::max_element(zp.begin(), zp.end());
    const float fact = static_cast<float>(kIhmax - 1) / (zmax - zmin);
    imi.resize(zp.size());
    for (std::size_t i = 0; i < zp.size(); ++i) {
        imi[i] = std::max(
            1, std::min(kIhmax, static_cast<int>(std::lround(1.F + ((zmax - zp[i]) * fact)))));
    }
    std::vector<int> order(zp.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int>(i) + 1;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return imi[static_cast<std::size_t>(a - 1)] < imi[static_cast<std::size_t>(b - 1)];
    });
    ind = order;
}

TEST(Swpart, PtFldMatchesReference) {
    std::mt19937 rng(11);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int trial = 0; trial < 10; ++trial) {
        std::uniform_int_distribution<int> sizes(6, 36);
        const Grid g = make_grid(sizes(rng), sizes(rng));
        std::vector<float> zp = spectrum(g, 1 + (trial % 6), rng);
        // Plateaus, which make watersheds of equal levels.
        if (trial % 3 == 1) {
            for (float& e : zp) {
                e = std::round(e * 8.F) / 8.F;
            }
            zp.front() += 1.F;
        }
        std::vector<int> imi;
        std::vector<int> ind;
        levels(zp, imi, ind);
        std::vector<int> imo_ref(zp.size(), 77);
        std::vector<int> imo_port(zp.size(), 77);
        int npart_ref = -1;
        int npart_port = -1;
        const std::string name = "trial " + std::to_string(trial);
        EXPECT_EQ(compare_routine(
                      name, g, trial == 0,
                      [&] {
                          __swpartmd_MOD_ptnghb();
                          __swpartmd_MOD_pt_fld(imi.data(), ind.data(), imo_ref.data(), zp.data(),
                                                &npart_ref);
                      },
                      [&](model::Modules& m, fortran::Io& io) {
                          ptnghb(m, io);
                          pt_fld(m, io, imi.data(), ind.data(), imo_port.data(), zp.data(),
                                 npart_port);
                      },
                      [&] {
                          std::string text = differential::mismatches<int>(imo_port, imo_ref);
                          if (npart_port != npart_ref) {
                              text += "NPART: " + std::to_string(npart_port) + " vs " +
                                      std::to_string(npart_ref) + "\n";
                          }
                          return text;
                      }),
                  "")
            << name;
    }
}

TEST(Swpart, PtmeanMatchesReference) {
    std::mt19937 rng(29);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int trial = 0; trial < 12; ++trial) {
        std::uniform_int_distribution<int> sizes(6, 36);
        const Grid g = make_grid(sizes(rng), sizes(rng));
        const std::vector<float> zp = spectrum(g, 3, rng);
        const int npi = trial % 6;
        std::uniform_int_distribution<int> label(0, npi);
        std::vector<int> imo(zp.size());
        for (int& v : imo) {
            v = label(rng);
        }
        std::uniform_real_distribution<float> wind(0.F, 20.F);
        std::uniform_real_distribution<float> direction(0.F, 360.F);
        const float uabs = trial % 4 == 0 ? 0.3F : wind(rng);
        const float udir = direction(rng);
        const float depth = 15.F;
        // Room for every partition, or for fewer.
        const int dimxp = trial % 3 == 2 ? 1 : 8;
        const auto xp_size = 7 * static_cast<std::size_t>(dimxp + 1);
        std::vector<float> xp_ref(xp_size, -5.F);
        std::vector<float> xp_port(xp_size, -5.F);
        std::vector<int> pmap_ref(static_cast<std::size_t>(dimxp), -1);
        std::vector<int> pmap_port(static_cast<std::size_t>(dimxp), -1);
        int npo_ref = -9;
        int npo_port = -9;
        const std::string name = "trial " + std::to_string(trial);
        EXPECT_EQ(compare_routine(
                      name, g, trial == 1,
                      [&] {
                          __swpartmd_MOD_ptmean(&npi, imo.data(), zp.data(), &depth, &uabs, &udir,
                                                g.wn.data(), g.spcsig.data(), g.spcdir.data(),
                                                &npo_ref, xp_ref.data(), &dimxp, pmap_ref.data());
                      },
                      [&](model::Modules& m, fortran::Io& io) {
                          ptmean(m, io, npi, imo.data(), zp.data(), depth, uabs, udir, g.wn.data(),
                                 g.spcsig.data(), g.spcdir.data(), npo_port, xp_port.data(), dimxp,
                                 pmap_port.data());
                      },
                      [&] {
                          std::string text = differential::mismatches<float>(xp_port, xp_ref);
                          text += differential::mismatches<int>(pmap_port, pmap_ref);
                          if (npo_port != npo_ref) {
                              text += "NPO: " + std::to_string(npo_port) + " vs " +
                                      std::to_string(npo_ref) + "\n";
                          }
                          return text;
                      }),
                  "")
            << name;
    }
}

}  // namespace
}  // namespace barracuda::swan
