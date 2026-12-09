// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFB, SWBRAGG1, SWBRAGG2, SWBRAGG3 and FILBRG against the reference:
// JONSWAP-like seas at depths from 0.5 to 1000 m on two frequency grids, so
// that kd falls on both sides of 5, sweep ranges that cover the circle, wrap
// around or are empty, stop frequencies from none to all, and the test point
// output into PLBRAG (TESTFL with ITEST 0, which writes nothing).
// - SWFB: bottom spectra FB on wave number grids of 2 to 65 points, odd and
//   even, with the spacings of bottom grids of 0.5 to 20 m, square as the
//   BRAGG command sets them up or not as a file gives them, and the default
//   cutoff, other ones and one that cuts off every difference. The wave
//   number differences fall below, inside and above the grid in x and y. At
//   the current point the spectrum is in some samples flat, below or at the
//   threshold of 1E-6, just above it, or negative.
// - SWBRAGG1: random bottom spectra FBDXY.
// - SWBRAGG2 and SWBRAGG3: FBD from SWFB or random.
// - FILBRG: MEMBRG from SWBRAGG3 or random.
// And that each adds only to the slots of REDC0 that SOURCE sets to zero.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/filbrg.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swbragg1.hpp"
#include "physics/swbragg2.hpp"
#include "physics/swbragg3.hpp"
#include "physics/swfb.hpp"
#include "solver/source.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

// gfortran's names for the module procedures.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swanbraggscat_MOD_swfb(float* fbd, const float* dep2, const float* kwave,
                                         const float* ecos, const float* esin);
extern "C" void __swanbraggscat_MOD_swbragg1(float* imatra, const float* ac2, const float* dep2,
                                             const float* kwave, const float* cgo,
                                             const float* spcsig, const int* idcmin,
                                             const int* idcmax, const int* isstop,
                                             const float* ecos, const float* esin, float* plbrag,
                                             float* redc0);
extern "C" void __swanbraggscat_MOD_swbragg2(float* imatra, const float* ac2, const float* dep2,
                                             const float* kwave, const float* cgo, const float* fbd,
                                             const float* spcsig, const int* idcmin,
                                             const int* idcmax, const int* isstop,
                                             const float* ecos, const float* esin, float* plbrag,
                                             float* redc0);
extern "C" void __swanbraggscat_MOD_swbragg3(float* membrg, const float* ac2, const float* dep2,
                                             const float* kwave, const float* cgo, const float* fbd,
                                             const float* spcsig, const float* ecos,
                                             const float* esin);
extern "C" void __swanbraggscat_MOD_filbrg(float* imatra, const int* idcmin, const int* idcmax,
                                           const int* isstop, const float* membrg, float* plbrag,
                                           float* redc0);
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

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
constexpr int kSamples = 16;

// The spectral grid of spec with 4 points in COMPDA, the 5 points of the
// stencil of the default scheme, and 3 test points. SOURCE gets ECOS(MDC) and
// ESIN(MDC) as SPCDIR(1,2) and SPCDIR(1,3).
struct Grid {
    test::SpectralGrid grid;

    [[nodiscard]] const float* ecos() const {
        return &grid.spcdir[static_cast<std::size_t>(grid.mdc)];
    }
    [[nodiscard]] const float* esin() const {
        return &grid.spcdir[2 * static_cast<std::size_t>(grid.mdc)];
    }
};

Grid setup(model::Modules& m, const GridSpec& spec) {
    Grid s{test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh)};
    m.swcomm3.mcgrd = 4;
    m.swcomm3.icmax = 5;
    m.swcomm4.nptst = 3;
    return s;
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

// What the routines share: the current point KCGRD(1), TESTFL and IPTST in the
// modules; DEP2(MCGRD) with the depth at the current point and other depths
// elsewhere, AC2(MDC,MSC,MCGRD) with a JONSWAP-like sea at each point, the
// sweep ranges and ISSTOP.
struct Sea {
    std::vector<float> dep2;
    std::vector<float> ac2;
    test::Sweep sweep;
    int isstop = 0;
};

Sea sea(model::Modules& m, const test::SpectralGrid& grid, float depth, int sample,
        std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    std::uniform_int_distribution<int> point(1, c3.mcgrd);
    std::uniform_int_distribution<int> test_point(1, c4.nptst);
    std::uniform_int_distribution<int> stop(0, c3.msc);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    c3.kcgrd(1) = point(rng);
    c4.testfl = (sample & 1) != 0;
    c4.iptst = test_point(rng);
    Sea s;
    for (int ip = 1; ip <= c3.mcgrd; ++ip) {
        const float d = ip == c3.kcgrd(1) ? depth : depth * (0.5F + unit(rng));
        s.dep2.push_back(d);
        const float height = unit(rng);
        const float hs = std::min(0.05F + 8.F * height * height, 0.6F * d);
        const float fp = 0.06F + 0.24F * unit(rng);
        const float dir = c3.pi2 * unit(rng);
        const float spread = 1.F + 9.F * unit(rng);
        const std::vector<float> spectrum = test::jonswap(m, grid, hs, fp, dir, spread, rng);
        s.ac2.insert(s.ac2.end(), spectrum.begin(), spectrum.end());
    }
    s.sweep = test::sweep(c3.mdc, c3.msc, rng);
    s.isstop = stop(rng);
    return s;
}

// The frequencies up to isstop at which kd is below 5, where the routines
// scatter, and at which it is not.
void count_depths(const test::Dispersion& waves, float depth, int isstop, int& shallow, int& deep) {
    for (std::size_t is = 0; is < static_cast<std::size_t>(isstop); ++is) {
        if (waves.kwave[is] * depth < 5.F) {
            ++shallow;
        } else {
            ++deep;
        }
    }
}

// IMATRA(MDC,MSC), PLBRAG(MDC,MSC,NPTST) and REDC0(MDC,MSC,MREDS) with random
// values, for the port and for the reference.
struct Terms {
    std::vector<float> imatra_in;
    std::vector<float> imatra;
    std::vector<float> plbrag;
    std::vector<float> redc0;
    std::vector<float> imatra_ref;
    std::vector<float> plbrag_ref;
    std::vector<float> redc0_ref;

    [[nodiscard]] bool scattered() const { return imatra_ref != imatra_in; }
};

Terms terms(const model::Modules& m, std::mt19937& rng) {
    const auto mdc = static_cast<std::size_t>(m.swcomm3.mdc);
    const auto msc = static_cast<std::size_t>(m.swcomm3.msc);
    const auto nptst = static_cast<std::size_t>(m.swcomm4.nptst);
    const auto mreds = static_cast<std::size_t>(model::Swcomm3::mreds);
    Terms t;
    t.imatra_in = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
    t.imatra = t.imatra_in;
    t.plbrag = test::uniform(rng, mdc * msc * nptst, -1.E-3F, 1.E-3F);
    t.redc0 = test::uniform(rng, mdc * msc * mreds, -1.E-3F, 1.E-3F);
    t.imatra_ref = t.imatra;
    t.plbrag_ref = t.plbrag;
    t.redc0_ref = t.redc0;
    return t;
}

// Expects the port's modules to equal the reference's.
void expect_same_modules(const model::Modules& m, const testing::Message& where) {
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
}

// Expects the port's terms and modules to equal the reference's.
void expect_same(const model::Modules& m, const Terms& t, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<float>(t.imatra, t.imatra_ref), "") << where;
    EXPECT_EQ(differential::mismatches<float>(t.plbrag, t.plbrag_ref), "") << where;
    EXPECT_EQ(differential::mismatches<float>(t.redc0, t.redc0_ref), "") << where;
    expect_same_modules(m, where);
}

// Spectral densities of the bottom (m4) from 1E-4 to 1E3, more of them small.
float density(std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float u = unit(rng);
    return 1.E3F * (u * u) * (u * u) + 1.E-4F;
}

// The bottom spectrum at the current point: rough, flat, up to the threshold of
// 1E-6 that SWFB returns at, just above it, negative, or rough with its last
// element NaN, which MAXVAL's MAX drops.
enum class Bottom : std::uint8_t { kRough, kFlat, kThreshold, kAbove, kNegative, kNaN };

Bottom bottom_kind(int sample) {
    switch (sample % 8) {
        case 5:
            return Bottom::kNegative;
        case 6:
            return sample < 8 ? Bottom::kFlat : Bottom::kThreshold;
        case 7:
            return Bottom::kAbove;
        case 3:
            return Bottom::kNaN;
        default:
            return Bottom::kRough;
    }
}

// The wave number space of the bottom spectrum: MKBX by MKBY points from 2 to
// 65, equal as the BRAGG command sets them to NREGB or not as from a file, at
// intervals of 2 pi / (MKBX dx) and 2 pi / (MKBY dy), for bottom grid spacings
// dx and dy of 0.5 to 20 m. The cutoff PBRAG(2) is the default of 5, another
// value, one that cuts off every difference (0.4), or none to speak of (100).
// FB(MKBX,MKBY,MCGRD) has densities everywhere, and at the current point as
// kind says.
void bottom(model::Modules& m, Bottom kind, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    auto& b = m.swanbraggscat;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> points(2, 65);
    std::uniform_int_distribution<int> cutoff(0, 3);
    const auto spacing = [&]() { return 0.5F * math::pow(40.F, unit(rng)); };
    b.mkbx = points(rng);
    b.mkby = unit(rng) < 0.5F ? b.mkbx : points(rng);
    b.dkbx = c3.pi2 / (spacing() * static_cast<float>(b.mkbx));
    b.dkby = c3.pi2 / (spacing() * static_cast<float>(b.mkby));
    const int cut = cutoff(rng);
    if (cut == 0) {
        c3.pbrag(2) = 5.F;
    } else if (cut == 1) {
        c3.pbrag(2) = 1.F + 19.F * unit(rng);
    } else if (cut == 2) {
        c3.pbrag(2) = 0.4F;
    } else {
        c3.pbrag(2) = 100.F;
    }
    auto& fb = b.fb;
    fb.allocate({b.mkbx, b.mkby, c3.mcgrd});
    for (int ip = 1; ip <= c3.mcgrd; ++ip) {
        for (int jk = 1; jk <= b.mkby; ++jk) {
            for (int ik = 1; ik <= b.mkbx; ++ik) {
                fb(ik, jk, ip) = density(rng);
            }
        }
    }
    const int kc = c3.kcgrd(1);
    std::uniform_int_distribution<int> ix(1, b.mkbx);
    std::uniform_int_distribution<int> iy(1, b.mkby);
    for (int jk = 1; jk <= b.mkby; ++jk) {
        for (int ik = 1; ik <= b.mkbx; ++ik) {
            float& value = fb(ik, jk, kc);
            if (kind == Bottom::kFlat) {
                value = 0.F;
            } else if (kind == Bottom::kThreshold || kind == Bottom::kAbove) {
                value = 1.E-6F * unit(rng);
            } else if (kind == Bottom::kNegative) {
                value = -value;
            }
        }
    }
    if (kind == Bottom::kThreshold) {
        fb(ix(rng), iy(rng), kc) = 1.E-6F;
    } else if (kind == Bottom::kAbove) {
        fb(ix(rng), iy(rng), kc) = std::nextafter(1.E-6F, 1.F);
    } else if (kind == Bottom::kNaN) {
        fb(b.mkbx, b.mkby, kc) = differential::kNaN;
    }
}

// Where SWFB's wave number differences go: frequencies with kd of 5 or more,
// cut off, and below, inside or above the wave number space in x and y.
struct Differences {
    int deep = 0;
    int cut = 0;
    std::array<int, 3> x{};
    std::array<int, 3> y{};
};

// The part of a wave number space of points at intervals dk, centred as SWFB
// centres it, that the difference l falls into.
std::size_t side(float l, int points, float dk) {
    const float low = -0.5F * static_cast<float>(points - (points % 2)) * dk;
    if (l <= low) {
        return 0;
    }
    return l < low + (static_cast<float>(points - 1) * dk) ? 1 : 2;
}

void count_differences(const model::Modules& m, const Grid& s, const test::Dispersion& waves,
                       float depth, Differences& c) {
    const auto& b = m.swanbraggscat;
    const float cutoff = m.swcomm3.pbrag(2);
    const auto mdc = static_cast<std::size_t>(s.grid.mdc);
    for (std::size_t is = 0; is < static_cast<std::size_t>(s.grid.msc); ++is) {
        const float k = waves.kwave[is];
        if (k * depth >= 5.F) {
            ++c.deep;
            continue;
        }
        const float shortest = k / cutoff;
        for (std::size_t id = 0; id < mdc; ++id) {
            for (std::size_t ida = 0; ida < mdc; ++ida) {
                const float lx = k * (s.ecos()[id] - s.ecos()[ida]);
                const float ly = k * (s.esin()[id] - s.esin()[ida]);
                if ((lx * lx) + (ly * ly) <= shortest * shortest) {
                    ++c.cut;
                    continue;
                }
                ++c.x.at(side(lx, b.mkbx, b.dkbx));
                ++c.y.at(side(ly, b.mkby, b.dkby));
            }
        }
    }
}

TEST(Swfb, MatchesReference) {
    std::mt19937 rng(771);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int returned = 0;
    int bragg = 0;
    Differences parts;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const Grid s = setup(m, spec);
        const auto size = static_cast<std::size_t>(spec.mdc) * static_cast<std::size_t>(spec.mdc) *
                          static_cast<std::size_t>(spec.msc);
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, s.grid, depth);
            for (int sample = 0; sample < kSamples; ++sample) {
                const Sea w = sea(m, s.grid, depth, sample, rng);
                const Bottom kind = bottom_kind(sample);
                bottom(m, kind, rng);
                // FBD(MDC,MDC,MSC) is INTENT(OUT).
                std::vector<float> fbd = test::uniform(rng, size, -1.F, 1.F);
                std::vector<float> fbd_ref = fbd;

                differential::store(m);
                swfb(m, io, fbd.data(), w.dep2.data(), waves.kwave.data(), s.ecos(), s.esin());
                __swanbraggscat_MOD_swfb(fbd_ref.data(), w.dep2.data(), waves.kwave.data(),
                                         s.ecos(), s.esin());
                const auto where = testing::Message()
                                   << "grid " << spec.mdc << "x" << spec.msc << ", depth " << depth
                                   << ", sample " << sample << ", MKBX " << m.swanbraggscat.mkbx
                                   << ", MKBY " << m.swanbraggscat.mkby << ", cutoff "
                                   << m.swcomm3.pbrag(2);
                EXPECT_EQ(differential::mismatches<float>(fbd, fbd_ref), "") << where;
                expect_same_modules(m, where);
                Differences here;
                count_differences(m, s, waves, depth, here);
                const bool interpolates = here.x.at(0) + here.x.at(1) + here.x.at(2) > 0;
                const bool nonzero = std::any_of(fbd_ref.begin(), fbd_ref.end(),
                                                 [](float value) { return value != 0.F; });
                if (kind == Bottom::kFlat || kind == Bottom::kThreshold) {
                    if (interpolates && !nonzero) {
                        ++returned;
                    }
                    continue;
                }
                if (nonzero) {
                    ++bragg;
                }
                parts.deep += here.deep;
                parts.cut += here.cut;
                for (std::size_t part = 0; part < 3; ++part) {
                    parts.x.at(part) += here.x.at(part);
                    parts.y.at(part) += here.y.at(part);
                }
            }
        }
    }
    // SWFB returns zeros at flat bottoms where it would interpolate, it
    // interpolates in most other cases, and the differences fall into each part
    // of the wave number space.
    EXPECT_GT(returned, 7);
    EXPECT_GT(bragg, 60);
    EXPECT_GT(parts.deep, 1400);
    EXPECT_GT(parts.cut, 600000);
    EXPECT_GT(parts.x.at(0), 85000);
    EXPECT_GT(parts.x.at(1), 1100000);
    EXPECT_GT(parts.x.at(2), 90000);
    EXPECT_GT(parts.y.at(0), 100000);
    EXPECT_GT(parts.y.at(1), 1100000);
    EXPECT_GT(parts.y.at(2), 105000);
}

// FBDXY(MDC,MDC,MSC,MCGRD) as SWFBXY fills it, here with random densities and
// zeros at the current point, and -1 elsewhere, which SWBRAGG1 must not read.
void random_fbdxy(model::Modules& m, std::mt19937& rng) {
    const auto& c3 = m.swcomm3;
    auto& fbdxy = m.swanbraggscat.fbdxy;
    fbdxy.allocate({c3.mdc, c3.mdc, c3.msc, c3.mcgrd}, -1.F);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const int kc = c3.kcgrd(1);
    for (int is = 1; is <= c3.msc; ++is) {
        for (int id = 1; id <= c3.mdc; ++id) {
            for (int ida = 1; ida <= c3.mdc; ++ida) {
                fbdxy(ida, id, is, kc) = unit(rng) < 0.2F ? 0.F : density(rng);
            }
        }
    }
}

// FBD(MDC,MDC,MSC) from SWFB on a rough bottom, or random.
std::vector<float> make_fbd(model::Modules& m, fortran::Io& io, const Grid& s,
                            const test::Dispersion& waves, const Sea& w, bool from_swfb,
                            std::mt19937& rng) {
    const auto size = static_cast<std::size_t>(s.grid.mdc) * static_cast<std::size_t>(s.grid.mdc) *
                      static_cast<std::size_t>(s.grid.msc);
    if (!from_swfb) {
        std::vector<float> fbd(size);
        for (float& value : fbd) {
            value = density(rng);
        }
        return fbd;
    }
    bottom(m, Bottom::kRough, rng);
    std::vector<float> fbd(size);
    swfb(m, io, fbd.data(), w.dep2.data(), waves.kwave.data(), s.ecos(), s.esin());
    return fbd;
}

TEST(Swbragg1, MatchesReference) {
    std::mt19937 rng(942);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int scattered = 0;
    int shallow = 0;
    int deep = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const Grid s = setup(m, spec);
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, s.grid, depth);
            for (int sample = 0; sample < kSamples; ++sample) {
                const Sea w = sea(m, s.grid, depth, sample, rng);
                random_fbdxy(m, rng);
                Terms t = terms(m, rng);

                differential::store(m);
                swbragg1(m, io, t.imatra.data(), w.ac2.data(), w.dep2.data(), waves.kwave.data(),
                         waves.cgo.data(), s.grid.spcsig.data(), w.sweep.idcmin.data(),
                         w.sweep.idcmax.data(), w.isstop, s.ecos(), s.esin(), t.plbrag.data(),
                         t.redc0.data());
                __swanbraggscat_MOD_swbragg1(t.imatra_ref.data(), w.ac2.data(), w.dep2.data(),
                                             waves.kwave.data(), waves.cgo.data(),
                                             s.grid.spcsig.data(), w.sweep.idcmin.data(),
                                             w.sweep.idcmax.data(), &w.isstop, s.ecos(), s.esin(),
                                             t.plbrag_ref.data(), t.redc0_ref.data());
                expect_same(m, t,
                            testing::Message() << "grid " << spec.mdc << "x" << spec.msc
                                               << ", depth " << depth << ", sample " << sample);
                if (t.scattered()) {
                    ++scattered;
                }
                count_depths(waves, depth, w.isstop, shallow, deep);
            }
        }
    }
    // Bragg scattering changes IMATRA in most cases, and frequencies up to
    // ISSTOP fall on both sides of kd = 5.
    EXPECT_GT(scattered, 65);
    EXPECT_GT(shallow, 1300);
    EXPECT_GT(deep, 550);
}

TEST(Swbragg2, MatchesReference) {
    std::mt19937 rng(1094);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int scattered = 0;
    int shallow = 0;
    int deep = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const Grid s = setup(m, spec);
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, s.grid, depth);
            for (int sample = 0; sample < kSamples; ++sample) {
                const Sea w = sea(m, s.grid, depth, sample, rng);
                const std::vector<float> fbd = make_fbd(m, io, s, waves, w, (sample & 2) == 0, rng);
                Terms t = terms(m, rng);

                differential::store(m);
                swbragg2(m, io, t.imatra.data(), w.ac2.data(), w.dep2.data(), waves.kwave.data(),
                         waves.cgo.data(), fbd.data(), s.grid.spcsig.data(), w.sweep.idcmin.data(),
                         w.sweep.idcmax.data(), w.isstop, s.ecos(), s.esin(), t.plbrag.data(),
                         t.redc0.data());
                __swanbraggscat_MOD_swbragg2(t.imatra_ref.data(), w.ac2.data(), w.dep2.data(),
                                             waves.kwave.data(), waves.cgo.data(), fbd.data(),
                                             s.grid.spcsig.data(), w.sweep.idcmin.data(),
                                             w.sweep.idcmax.data(), &w.isstop, s.ecos(), s.esin(),
                                             t.plbrag_ref.data(), t.redc0_ref.data());
                expect_same(m, t,
                            testing::Message() << "grid " << spec.mdc << "x" << spec.msc
                                               << ", depth " << depth << ", sample " << sample);
                if (t.scattered()) {
                    ++scattered;
                }
                count_depths(waves, depth, w.isstop, shallow, deep);
            }
        }
    }
    // As for SWBRAGG1.
    EXPECT_GT(scattered, 60);
    EXPECT_GT(shallow, 1300);
    EXPECT_GT(deep, 650);
}

TEST(Swbragg3, MatchesReference) {
    std::mt19937 rng(1247);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int scattered = 0;
    int shallow = 0;
    int deep = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const Grid s = setup(m, spec);
        const auto size = static_cast<std::size_t>(spec.mdc) * static_cast<std::size_t>(spec.msc) *
                          static_cast<std::size_t>(m.swcomm3.mcgrd);
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, s.grid, depth);
            for (int sample = 0; sample < kSamples; ++sample) {
                const Sea w = sea(m, s.grid, depth, sample, rng);
                const std::vector<float> fbd = make_fbd(m, io, s, waves, w, (sample & 2) == 0, rng);
                // MEMBRG(MDC,MSC,MCGRD), of which SWBRAGG3 sets the current point.
                std::vector<float> membrg = test::uniform(rng, size, -1.E-3F, 1.E-3F);
                std::vector<float> membrg_ref = membrg;

                differential::store(m);
                swbragg3(m, io, membrg.data(), w.ac2.data(), w.dep2.data(), waves.kwave.data(),
                         waves.cgo.data(), fbd.data(), s.grid.spcsig.data(), s.ecos(), s.esin());
                __swanbraggscat_MOD_swbragg3(membrg_ref.data(), w.ac2.data(), w.dep2.data(),
                                             waves.kwave.data(), waves.cgo.data(), fbd.data(),
                                             s.grid.spcsig.data(), s.ecos(), s.esin());
                const auto where = testing::Message()
                                   << "grid " << spec.mdc << "x" << spec.msc << ", depth " << depth
                                   << ", sample " << sample;
                EXPECT_EQ(differential::mismatches<float>(membrg, membrg_ref), "") << where;
                expect_same_modules(m, where);
                const auto bins =
                    static_cast<std::size_t>(spec.mdc) * static_cast<std::size_t>(spec.msc);
                const auto here = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1) * bins;
                if (std::any_of(membrg_ref.begin() + static_cast<std::ptrdiff_t>(here),
                                membrg_ref.begin() + static_cast<std::ptrdiff_t>(here + bins),
                                [](float value) { return value != 0.F; })) {
                    ++scattered;
                }
                count_depths(waves, depth, spec.msc, shallow, deep);
            }
        }
    }
    // Bragg scattering is nonzero in most cases, and the frequencies fall on
    // both sides of kd = 5.
    EXPECT_GT(scattered, 80);
    EXPECT_GT(shallow, 2200);
    EXPECT_GT(deep, 1600);
}

TEST(Filbrg, MatchesReference) {
    std::mt19937 rng(1382);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int filled = 0;
    int unchanged = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const Grid s = setup(m, spec);
        const auto size = static_cast<std::size_t>(spec.mdc) * static_cast<std::size_t>(spec.msc) *
                          static_cast<std::size_t>(m.swcomm3.mcgrd);
        for (const float depth : kDepths) {
            const test::Dispersion waves = stencil(m, io, s.grid, depth);
            for (int sample = 0; sample < kSamples; ++sample) {
                const Sea w = sea(m, s.grid, depth, sample, rng);
                // MEMBRG(MDC,MSC,MCGRD) from SWBRAGG3 at the current point, or random.
                std::vector<float> membrg = test::uniform(rng, size, -1.E-3F, 1.E-3F);
                if ((sample & 2) == 0) {
                    const std::vector<float> fbd = make_fbd(m, io, s, waves, w, true, rng);
                    swbragg3(m, io, membrg.data(), w.ac2.data(), w.dep2.data(), waves.kwave.data(),
                             waves.cgo.data(), fbd.data(), s.grid.spcsig.data(), s.ecos(),
                             s.esin());
                }
                Terms t = terms(m, rng);

                differential::store(m);
                filbrg(m, io, t.imatra.data(), w.sweep.idcmin.data(), w.sweep.idcmax.data(),
                       w.isstop, membrg.data(), t.plbrag.data(), t.redc0.data());
                __swanbraggscat_MOD_filbrg(t.imatra_ref.data(), w.sweep.idcmin.data(),
                                           w.sweep.idcmax.data(), &w.isstop, membrg.data(),
                                           t.plbrag_ref.data(), t.redc0_ref.data());
                expect_same(m, t,
                            testing::Message() << "grid " << spec.mdc << "x" << spec.msc
                                               << ", depth " << depth << ", sample " << sample);
                if (t.scattered()) {
                    ++filled;
                } else {
                    ++unchanged;
                }
            }
        }
    }
    // FILBRG changes IMATRA in most cases, and in some not at all.
    EXPECT_GT(filled, 80);
    EXPECT_GT(unchanged, 30);
}

// SWBRAGG1, SWBRAGG2 and FILBRG add the scattering to REDC0 after SOURCE has
// set to zero the slots of source_slots, where SWAN's SOURCE sets them all.
// Every slot the reference writes for each IBRAG must be one of them, or a
// point's REDC0 keeps the scattering of the points before it.
TEST(Bragg, AddsOnlyToSlotsSourceClears) {
    std::mt19937 rng(1517);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    model::Modules m{};
    fortran::Io io;
    const Grid s = setup(m, kGrids[0]);
    const float depth = 5.F;
    const test::Dispersion waves = stencil(m, io, s.grid, depth);
    Sea w = sea(m, s.grid, depth, 0, rng);
    w.isstop = m.swcomm3.msc;
    const auto bins =
        static_cast<std::size_t>(m.swcomm3.mdc) * static_cast<std::size_t>(m.swcomm3.msc);
    const auto written = [&](const std::vector<float>& redc0, int k) {
        const auto first =
            redc0.begin() + static_cast<std::ptrdiff_t>(bins * static_cast<std::size_t>(k - 1));
        return std::any_of(first, first + static_cast<std::ptrdiff_t>(bins),
                           [](float value) { return value != 0.F; });
    };
    for (const int ibrag : {1, 2, 3}) {
        m.swcomm3.ibrag = ibrag;
        Terms t = terms(m, rng);
        std::fill(t.redc0_ref.begin(), t.redc0_ref.end(), 0.F);
        if (ibrag == 1) {
            random_fbdxy(m, rng);
            differential::store(m);
            __swanbraggscat_MOD_swbragg1(t.imatra_ref.data(), w.ac2.data(), w.dep2.data(),
                                         waves.kwave.data(), waves.cgo.data(), s.grid.spcsig.data(),
                                         w.sweep.idcmin.data(), w.sweep.idcmax.data(), &w.isstop,
                                         s.ecos(), s.esin(), t.plbrag_ref.data(),
                                         t.redc0_ref.data());
        } else if (ibrag == 2) {
            const std::vector<float> fbd = make_fbd(m, io, s, waves, w, true, rng);
            differential::store(m);
            __swanbraggscat_MOD_swbragg2(t.imatra_ref.data(), w.ac2.data(), w.dep2.data(),
                                         waves.kwave.data(), waves.cgo.data(), fbd.data(),
                                         s.grid.spcsig.data(), w.sweep.idcmin.data(),
                                         w.sweep.idcmax.data(), &w.isstop, s.ecos(), s.esin(),
                                         t.plbrag_ref.data(), t.redc0_ref.data());
        } else {
            const std::vector<float> membrg = test::uniform(
                rng, bins * static_cast<std::size_t>(m.swcomm3.mcgrd), -1.E-3F, 1.E-3F);
            differential::store(m);
            __swanbraggscat_MOD_filbrg(t.imatra_ref.data(), w.sweep.idcmin.data(),
                                       w.sweep.idcmax.data(), &w.isstop, membrg.data(),
                                       t.plbrag_ref.data(), t.redc0_ref.data());
        }
        const SourceSlots slots = source_slots(m.swcomm3, m.swcomm2);
        for (int k = 1; k <= model::Swcomm3::mreds; ++k) {
            EXPECT_TRUE(!written(t.redc0_ref, k) || ((slots.redc0 >> (k - 1)) & 1U) != 0U)
                << "IBRAG " << ibrag << ": the scattering adds to REDC0 slot " << k
                << ", which SOURCE doesn't set to zero";
        }
        EXPECT_TRUE(written(t.redc0_ref, 3)) << "IBRAG " << ibrag;
    }
}

}  // namespace
}  // namespace barracuda::swan
