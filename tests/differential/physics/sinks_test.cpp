// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SICE, SMUD, STURBV and SVEG against the reference: JONSWAP-like seas at
// depths from 0.5 to 1000 m on two frequency grids, sweep ranges that cover
// the circle, wrap around or are empty, stop frequencies from none to all, and
// the test point output into PLICE, PLMUD, PLTURB and PLVEGT (TESTFL with
// ITEST 0, which writes nothing).
// - SICE: each method (IICE 3 R19, 4 D15, 5 M18 and 6 R21B) at the defaults
//   of the SICE command and at other coefficients, in open water and with ice
//   fractions up to 1 and thicknesses up to 3 m.
// - SMUD: frequencies on both sides of its kd < 10 gate.
// - STURBV: a positive, zero or negative viscosity, ITURBV 1 and 2, and kd
//   beyond its cap of 30.
// - SVEG: IVEG 1 with the water level above the vegetation, in the first
//   layer, at its top or in a higher layer, and with kd beyond 10; IVEG 2
//   without vegetation and with kd on both sides of 20; one to four layers,
//   with and without VARNPL.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/sice.hpp"
#include "physics/smud.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/sturbv.hpp"
#include "physics/sveg.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void sice_(float* imatda, const int* idcmin, const int* idcmax, const int* isstop,
                      float* dissc1, float* plice, const float* aiceloc, const float* hiceloc,
                      const float* spcsig, const float* cg);
extern "C" void smud_(const float* dep2, float* imatda, const float* kmud, const float* cgmud,
                      const float* dmw, const int* idcmin, const int* idcmax, const int* isstop,
                      float* dissc1, float* plmud);
extern "C" void sturbv_(const float* turbv2, const float* dep2, float* imatda, const int* idcmin,
                        const int* idcmax, const int* isstop, const float* kwave, float* dissc1,
                        float* plturb);
extern "C" void sveg_(const float* dep2, float* imatda, const float* etot, const float* smebrk,
                      const float* kwave, const float* kmespc, float* plvegt, const int* idcmin,
                      const int* idcmax, const int* isstop, float* dissc1, const float* npla2);

namespace barracuda::swan {
namespace {

struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
};
constexpr GridSpec kGrids[] = {{36, 40, 0.04F, 1.F}, {24, 30, 0.05F, 0.6F}};
constexpr float kDepths[] = {0.5F, 2.F, 5.F, 20.F, 50.F, 200.F, 1000.F};

// The spectral grid of spec with 4 points in COMPDA, the 5 points of the
// stencil of the default scheme, and 3 test points.
test::SpectralGrid setup(model::Modules& m, const GridSpec& spec) {
    test::SpectralGrid grid = test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
    m.swcomm3.mcgrd = 4;
    m.swcomm3.icmax = 5;
    m.swcomm4.nptst = 3;
    return grid;
}

// KWAVE(MSC,MICMAX) and CGO(MSC,MICMAX) on a stencil whose first point, the
// current one, has the given depth.
test::Dispersion stencil(model::Modules& m, fortran::Io& io, const test::SpectralGrid& grid,
                         float depth) {
    std::vector<float> depths(static_cast<std::size_t>(model::Swcomm3::micmax));
    for (std::size_t ic = 0; ic < depths.size(); ++ic) {
        depths[ic] = depth * (1.F + 0.5F * static_cast<float>(ic));
    }
    return test::dispersion(m, io, grid, depths);
}

// What the four routines share: the current point KCGRD(1), TESTFL and IPTST
// in the modules; DEP2(MCGRD) with the depth at the current point and other
// depths elsewhere, the sweep ranges and ISSTOP; and IMATDA(MDC,MSC),
// DISSC1(MDC,MSC,MDISP) and the test point output PL*(MDC,MSC,NPTST) of the
// port and of the reference.
struct Common {
    std::vector<float> dep2;
    test::Sweep sweep;
    int isstop = 0;
    std::vector<float> imatda_in;
    std::vector<float> imatda;
    std::vector<float> dissc1;
    std::vector<float> plout;
    std::vector<float> imatda_ref;
    std::vector<float> dissc1_ref;
    std::vector<float> plout_ref;

    [[nodiscard]] bool dissipated() const { return imatda_ref != imatda_in; }
};

Common common(model::Modules& m, float depth, int sample, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto mdisp = static_cast<std::size_t>(model::Swcomm3::mdisp);
    const auto nptst = static_cast<std::size_t>(c4.nptst);
    std::uniform_int_distribution<int> point(1, c3.mcgrd);
    std::uniform_int_distribution<int> test_point(1, c4.nptst);
    std::uniform_int_distribution<int> stop(0, c3.msc);
    std::uniform_real_distribution<float> around(0.5F, 1.5F);
    c3.kcgrd(1) = point(rng);
    c4.testfl = (sample & 1) != 0;
    c4.iptst = test_point(rng);
    Common s;
    for (int ip = 1; ip <= c3.mcgrd; ++ip) {
        s.dep2.push_back(ip == c3.kcgrd(1) ? depth : depth * around(rng));
    }
    s.sweep = test::sweep(c3.mdc, c3.msc, rng);
    s.isstop = stop(rng);
    s.imatda_in = test::uniform(rng, mdc * msc, 0.F, 1.E-3F);
    s.imatda = s.imatda_in;
    s.dissc1 = test::uniform(rng, mdc * msc * mdisp, 0.F, 1.E-3F);
    s.plout = test::uniform(rng, mdc * msc * nptst, -1.E-3F, 1.E-3F);
    s.imatda_ref = s.imatda;
    s.dissc1_ref = s.dissc1;
    s.plout_ref = s.plout;
    return s;
}

// Expects the port's outputs and modules to equal the reference's.
void expect_same(const model::Modules& m, const Common& s, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<float>(s.imatda, s.imatda_ref), "") << where;
    EXPECT_EQ(differential::mismatches<float>(s.dissc1, s.dissc1_ref), "") << where;
    EXPECT_EQ(differential::mismatches<float>(s.plout, s.plout_ref), "") << where;
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
}

TEST(Sice, MatchesReference) {
    std::mt19937 rng(1354);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::array<int, 7> dissipated{};
    int open_water = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = setup(m, spec);
        auto& c3 = m.swcomm3;
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, grid, depth);
            for (int iice = 3; iice <= 6; ++iice) {
                c3.iice = iice;
                for (int sample = 0; sample < 8; ++sample) {
                    Common s = common(m, depth, sample, rng);
                    // The defaults of the SICE command, or other coefficients.
                    const bool defaults = (sample & 2) == 0;
                    const auto vary = [&](float value) {
                        return defaults ? value : value * (0.5F + unit(rng));
                    };
                    const auto extra = [&](float low, float high) {
                        return defaults ? 0.F : low + (high - low) * unit(rng);
                    };
                    if (iice == 3) {
                        c3.psice(2) = extra(0.F, 1.E-6F);
                        c3.psice(3) = extra(0.F, 1.E-5F);
                        c3.psice(4) = vary(1.06E-3F);
                        c3.psice(5) = extra(-1.E-3F, 1.E-3F);
                        c3.psice(6) = vary(2.3E-2F);
                        c3.psice(7) = extra(-1.E-2F, 1.E-2F);
                        c3.psice(8) = extra(-1.E-2F, 1.E-2F);
                    } else if (iice == 4) {
                        c3.psice(1) = vary(0.1F);
                    } else if (iice == 5) {
                        c3.psice(1) = vary(0.059F);
                    } else {
                        c3.psice(1) = vary(2.9F);
                        c3.psice(2) = vary(4.5F);
                    }
                    const bool ice = unit(rng) >= 0.2F;
                    const float aiceloc = ice ? 1.F - unit(rng) : 0.F;
                    const float hiceloc = 0.05F + 2.95F * unit(rng);

                    differential::store(m);
                    sice(m, io, s.imatda.data(), s.sweep.idcmin.data(), s.sweep.idcmax.data(),
                         s.isstop, s.dissc1.data(), s.plout.data(), aiceloc, hiceloc,
                         grid.spcsig.data(), waves.cgo.data());
                    sice_(s.imatda_ref.data(), s.sweep.idcmin.data(), s.sweep.idcmax.data(),
                          &s.isstop, s.dissc1_ref.data(), s.plout_ref.data(), &aiceloc, &hiceloc,
                          grid.spcsig.data(), waves.cgo.data());
                    expect_same(m, s,
                                testing::Message()
                                    << "grid " << grid.mdc << "x" << grid.msc << ", depth " << depth
                                    << ", IICE " << iice << ", sample " << sample);
                    if (s.dissipated()) {
                        ++dissipated.at(static_cast<std::size_t>(iice));
                    }
                    if (!ice) {
                        ++open_water;
                    }
                }
            }
        }
    }
    // Each method dissipates in most cases, and some are in open water.
    for (int iice = 3; iice <= 6; ++iice) {
        EXPECT_GT(dissipated.at(static_cast<std::size_t>(iice)), 40) << "IICE " << iice;
    }
    EXPECT_GT(open_water, 45);
}

TEST(Smud, MatchesReference) {
    std::mt19937 rng(1185);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int dissipated = 0;
    int shallow = 0;
    int deep = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = setup(m, spec);
        const auto size =
            static_cast<std::size_t>(m.swcomm3.msc) * static_cast<std::size_t>(m.swcomm3.icmax);
        for (const float depth : kDepths) {
            // SOURCE passes KWAVE and CGO as KMUD and CGMUD.
            const test::Dispersion waves = stencil(m, io, grid, depth);
            for (int sample = 0; sample < 16; ++sample) {
                Common s = common(m, depth, sample, rng);
                // DMW(MSC,ICMAX), the decay rate of the amplitude, from 1E-6 to 1E-2 per m.
                std::vector<float> dmw(size);
                for (float& rate : dmw) {
                    rate = math::pow(10.F, -6.F + 4.F * unit(rng));
                }

                differential::store(m);
                smud(m, io, s.dep2.data(), s.imatda.data(), waves.kwave.data(), waves.cgo.data(),
                     dmw.data(), s.sweep.idcmin.data(), s.sweep.idcmax.data(), s.isstop,
                     s.dissc1.data(), s.plout.data());
                smud_(s.dep2.data(), s.imatda_ref.data(), waves.kwave.data(), waves.cgo.data(),
                      dmw.data(), s.sweep.idcmin.data(), s.sweep.idcmax.data(), &s.isstop,
                      s.dissc1_ref.data(), s.plout_ref.data());
                expect_same(m, s,
                            testing::Message() << "grid " << grid.mdc << "x" << grid.msc
                                               << ", depth " << depth << ", sample " << sample);
                if (s.dissipated()) {
                    ++dissipated;
                }
                for (std::size_t is = 0; is < static_cast<std::size_t>(s.isstop); ++is) {
                    if (waves.kwave[is] * depth < 10.F) {
                        ++shallow;
                    } else {
                        ++deep;
                    }
                }
            }
        }
    }
    // Mud dissipates in most cases, and frequencies up to ISSTOP fall on both
    // sides of the gate.
    EXPECT_GT(dissipated, 100);
    EXPECT_GT(shallow, 1400);
    EXPECT_GT(deep, 480);
}

TEST(Sturbv, MatchesReference) {
    std::mt19937 rng(1040);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int dissipated = 0;
    int calm = 0;
    int other = 0;
    int capped = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = setup(m, spec);
        auto& c3 = m.swcomm3;
        // SIGPOW(MSC,6) of M_WCAP as SwanIEM fills it.
        auto& sigpow = m.m_wcap.sigpow;
        sigpow.allocate({c3.msc, 6});
        for (int is = 1; is <= c3.msc; ++is) {
            const float sigma = grid.sigma(is);
            sigpow(is, 1) = sigma;
            sigpow(is, 2) = sigma * sigma;
            for (int j = 3; j <= 6; ++j) {
                sigpow(is, j) = sigma * sigpow(is, j - 1);
            }
        }
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, grid, depth);
            for (int sample = 0; sample < 16; ++sample) {
                Common s = common(m, depth, sample, rng);
                // The TURBULENCE command's default coefficient or another; ITURBV 2
                // is no formulation.
                c3.iturbv = sample % 8 == 6 ? 2 : 1;
                c3.pturbv(1) = (sample & 2) == 0 ? 0.01F : 0.002F + 0.05F * unit(rng);
                // TURBV2(MCGRD), eddy viscosities from 1E-5 to 0.1 m2/s, and none or a
                // negative one at the current point in some cases.
                std::vector<float> turbv2(static_cast<std::size_t>(c3.mcgrd));
                for (float& viscosity : turbv2) {
                    viscosity = math::pow(10.F, -5.F + 4.F * unit(rng));
                }
                float& viscloc = turbv2[static_cast<std::size_t>(c3.kcgrd(1) - 1)];
                const float draw = unit(rng);
                if (draw < 0.1F) {
                    viscloc = 0.F;
                } else if (draw < 0.2F) {
                    viscloc = -1.E-3F * (1.F - unit(rng));
                }
                const bool active = draw >= 0.2F;

                differential::store(m);
                sturbv(m, io, turbv2.data(), s.dep2.data(), s.imatda.data(), s.sweep.idcmin.data(),
                       s.sweep.idcmax.data(), s.isstop, waves.kwave.data(), s.dissc1.data(),
                       s.plout.data());
                sturbv_(turbv2.data(), s.dep2.data(), s.imatda_ref.data(), s.sweep.idcmin.data(),
                        s.sweep.idcmax.data(), &s.isstop, waves.kwave.data(), s.dissc1_ref.data(),
                        s.plout_ref.data());
                expect_same(m, s,
                            testing::Message() << "grid " << grid.mdc << "x" << grid.msc
                                               << ", depth " << depth << ", sample " << sample);
                if (s.dissipated()) {
                    ++dissipated;
                }
                if (!active) {
                    ++calm;
                } else if (c3.iturbv != 1) {
                    ++other;
                } else {
                    for (std::size_t is = 0; is < static_cast<std::size_t>(s.isstop); ++is) {
                        if (waves.kwave[is] * depth > 30.F) {
                            ++capped;
                        }
                    }
                }
            }
        }
    }
    // Turbulence dissipates in most cases; the others have no viscosity or
    // ITURBV 2; and kd exceeds the cap at some frequencies.
    EXPECT_GT(dissipated, 70);
    EXPECT_GT(calm, 20);
    EXPECT_GT(other, 10);
    EXPECT_GT(capped, 190);
}

// Where the water level of SVEG's IVEG 1 is: above the vegetation, below the
// top of the first layer, at the top of the first layer, or in a higher layer.
constexpr std::size_t kAbove = 0;
constexpr std::size_t kFirst = 1;
constexpr std::size_t kTop = 2;
constexpr std::size_t kHigher = 3;

TEST(Sveg, MatchesReference) {
    std::mt19937 rng(553);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> layers(1, 4);
    std::uniform_int_distribution<int> stems(1, 1000);
    std::array<int, 4> levels{};
    int deep = 0;
    int bare = 0;
    int short_waves = 0;
    std::array<int, 3> dissipated{};
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = setup(m, spec);
        auto& c3 = m.swcomm3;
        auto& genarr = m.m_genarr;
        const auto mdc = static_cast<std::size_t>(c3.mdc);
        genarr.spcsig.allocate({c3.msc});
        for (int is = 1; is <= c3.msc; ++is) {
            genarr.spcsig(is) = grid.sigma(is);
        }
        genarr.ac2.allocate({c3.mdc, c3.msc, c3.mcgrd});
        std::uniform_int_distribution<int> mean_bin(c3.msc / 4, c3.msc / 2);
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, grid, depth);
            for (int iveg = 1; iveg <= 2; ++iveg) {
                c3.iveg = iveg;
                for (int sample = 0; sample < 24; ++sample) {
                    Common s = common(m, depth, sample, rng);
                    const int kcgrd = c3.kcgrd(1);
                    float etot = 0.F;
                    for (int ip = 1; ip <= c3.mcgrd; ++ip) {
                        const float dep = s.dep2[static_cast<std::size_t>(ip - 1)];
                        const float hs = std::min(0.1F + 8.F * unit(rng) * unit(rng), 0.6F * dep);
                        const std::vector<float> spectrum = test::jonswap(
                            m, grid, hs, 0.06F + 0.24F * unit(rng), c3.pi2 * unit(rng), 2.F, rng);
                        for (int is = 1; is <= c3.msc; ++is) {
                            for (int id = 1; id <= c3.mdc; ++id) {
                                genarr.ac2(id, is, ip) =
                                    spectrum[static_cast<std::size_t>(id - 1) +
                                             (mdc * static_cast<std::size_t>(is - 1))];
                            }
                        }
                        if (ip == kcgrd) {
                            etot = hs * hs / 16.F;
                        }
                    }
                    // SINTGRL's mean frequency and wave number, near a frequency in
                    // the lower half.
                    const int mean = mean_bin(rng);
                    const float smebrk = grid.sigma(mean) * (0.9F + 0.2F * unit(rng));
                    const float kmespc =
                        waves.kwave[static_cast<std::size_t>(mean - 1)] * (0.9F + 0.2F * unit(rng));

                    // The layers of the VEGETATION command; IVEG 2 with more than one
                    // only warns.
                    const int ilmax = iveg == 1 ? layers(rng) : (sample % 6 == 5 ? 2 : 1);
                    c3.ilmax = ilmax;
                    // With VARNPL, NPLA2 gives the plants per m2, and the stems per
                    // layer are a few per plant.
                    const bool varnpl = (sample & 2) != 0;
                    m.swcomm2.varnpl = varnpl;
                    genarr.layh.allocate({ilmax});
                    genarr.vegdil.allocate({ilmax});
                    genarr.vegnsl.allocate({ilmax});
                    genarr.vegdrl.allocate({ilmax});
                    for (int il = 1; il <= ilmax; ++il) {
                        const int nstems = varnpl ? 1 + (stems(rng) % 3) : stems(rng);
                        genarr.layh(il) = 0.2F + unit(rng);
                        genarr.vegdil(il) = 0.002F + 0.048F * unit(rng);
                        genarr.vegnsl(il) = static_cast<float>(nstems);
                        genarr.vegdrl(il) = 0.1F + 1.9F * unit(rng);
                    }
                    // Scale the layers so that the water level is above them, in
                    // the first, or in the one picked (at the top of the first
                    // exactly if that one is the first).
                    const auto level = static_cast<std::size_t>(sample % 3);
                    if (level == kAbove) {
                        float raw = 0.F;
                        for (int il = 1; il <= ilmax; ++il) {
                            raw = raw + genarr.layh(il);
                        }
                        const float scale = depth * (0.1F + 0.8F * unit(rng)) / raw;
                        for (int il = 1; il <= ilmax; ++il) {
                            genarr.layh(il) = genarr.layh(il) * scale;
                        }
                    } else if (level == kFirst) {
                        genarr.layh(1) = depth * (1.1F + 2.F * unit(rng));
                    } else {
                        std::uniform_int_distribution<int> layer(1, ilmax);
                        const int top = layer(rng);
                        if (top == 1) {
                            genarr.layh(1) = depth;
                        } else {
                            float below = 0.F;
                            for (int il = 1; il < top; ++il) {
                                below = below + genarr.layh(il);
                            }
                            const float scale =
                                depth / (below + (0.05F + 0.95F * unit(rng)) * genarr.layh(top));
                            for (int il = 1; il <= ilmax; ++il) {
                                genarr.layh(il) = genarr.layh(il) * scale;
                            }
                        }
                    }
                    // A NaN layer height in the last sample, which makes the
                    // vegetation height NaN and MIN(SLAYH,DEP2) the depth.
                    if (sample == 23) {
                        genarr.layh(1) = differential::kNaN;
                    }
                    // Plants per m2 from 0 to 1000; none at the current point, or no
                    // drag in the first layer, in some cases.
                    std::vector<float> npla2 =
                        test::uniform(rng, static_cast<std::size_t>(c3.mcgrd), 0.F, 1000.F);
                    bool bare_here = false;
                    if (unit(rng) < 0.15F) {
                        if ((sample & 4) != 0) {
                            npla2[static_cast<std::size_t>(kcgrd - 1)] = 0.F;
                            bare_here = varnpl;
                        } else {
                            genarr.vegdrl(1) = 0.F;
                            bare_here = true;
                        }
                    }

                    differential::store(m);
                    sveg(m, io, s.dep2.data(), s.imatda.data(), etot, smebrk, waves.kwave.data(),
                         kmespc, s.plout.data(), s.sweep.idcmin.data(), s.sweep.idcmax.data(),
                         s.isstop, s.dissc1.data(), npla2.data());
                    sveg_(s.dep2.data(), s.imatda_ref.data(), &etot, &smebrk, waves.kwave.data(),
                          &kmespc, s.plout_ref.data(), s.sweep.idcmin.data(), s.sweep.idcmax.data(),
                          &s.isstop, s.dissc1_ref.data(), npla2.data());
                    expect_same(m, s,
                                testing::Message()
                                    << "grid " << grid.mdc << "x" << grid.msc << ", depth " << depth
                                    << ", IVEG " << iveg << ", sample " << sample);
                    if (s.dissipated()) {
                        ++dissipated.at(static_cast<std::size_t>(iveg));
                    }
                    if (iveg == 1) {
                        float slayh = 0.F;
                        for (int il = 1; il <= ilmax; ++il) {
                            slayh = slayh + genarr.layh(il);
                        }
                        if (kmespc * depth > 10.F) {
                            ++deep;
                        } else if (depth > slayh) {
                            ++levels.at(kAbove);
                        } else if (depth < genarr.layh(1)) {
                            ++levels.at(kFirst);
                        } else if (depth <= genarr.layh(1)) {
                            ++levels.at(kTop);
                        } else {
                            ++levels.at(kHigher);
                        }
                    } else if (bare_here) {
                        ++bare;
                    } else {
                        for (std::size_t is = 0; is < static_cast<std::size_t>(s.isstop); ++is) {
                            if (waves.kwave[is] * depth >= 20.F) {
                                ++short_waves;
                            }
                        }
                    }
                }
            }
        }
    }
    // Vegetation dissipates in most cases of both methods; the water level of
    // IVEG 1 is at each place in some, and kd exceeds 10 in others; IVEG 2 has
    // no vegetation in some, and kd from 20 at some frequencies.
    EXPECT_GT(dissipated[1], 110);
    EXPECT_GT(dissipated[2], 140);
    EXPECT_GT(levels[kAbove], 40);
    EXPECT_GT(levels[kFirst], 40);
    EXPECT_GT(levels[kTop], 20);
    EXPECT_GT(levels[kHigher], 20);
    EXPECT_GT(deep, 35);
    EXPECT_GT(bare, 20);
    EXPECT_GT(short_waves, 440);
}

}  // namespace
}  // namespace barracuda::swan
