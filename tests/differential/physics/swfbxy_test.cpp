// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFBXY against the reference: the bottom spectrum at the wave number
// differences of every point of a grid of 9 points, on two spectral grids,
// with the wave number spaces and cutoffs that bragg_test.cpp gives SWFB.
// - At each point the bottom spectrum FB is rough, flat, up to the threshold
//   of 1E-6 that SWFBXY skips a point at, just above it, negative, or rough
//   with a NaN, which MAXVAL drops; the depth is dry (DEPMIN or less) or
//   from 0.5 to 1000 m.
// - Without mud, and with mud (IMUD 1), its layer uniform (PMUD(1)) or
//   varying (MUDL2), and thin enough that KSCIP2 keeps KSCIP1's wave
//   numbers at some points.
// - FBDXY starts unallocated, or allocated and full of other values.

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
#include "physics/spectral_inputs.hpp"
#include "physics/swfbxy.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

// gfortran's name for the module procedure.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swanbraggscat_MOD_swfbxy(const float* dep2, const float* mudl2,
                                           const float* spcsig, const float* spcdir);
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
constexpr int kPoints = 9;
constexpr int kSamples = 12;
constexpr float kDepmin = 0.05F;

// The bottom spectrum at a point: rough, flat, up to the threshold of 1E-6,
// just above it, negative, or rough with its last element NaN.
enum class Bottom : std::uint8_t { kRough, kFlat, kThreshold, kAbove, kNegative, kNaN };

Bottom bottom_kind(int ip, int sample) {
    switch ((ip + sample) % 9) {
        case 2:
            return Bottom::kFlat;
        case 4:
            return Bottom::kThreshold;
        case 5:
            return Bottom::kAbove;
        case 6:
            return Bottom::kNegative;
        case 8:
            return Bottom::kNaN;
        default:
            return Bottom::kRough;
    }
}

// Spectral densities of the bottom (m4) from 1E-4 to 1E3, more of them small.
float density(std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float u = unit(rng);
    return 1.E3F * (u * u) * (u * u) + 1.E-4F;
}

// The wave number space of the bottom spectrum, MKBX by MKBY points from 2 to
// 65, equal or not, at intervals for bottom grid spacings of 0.5 to 20 m, and
// the cutoff PBRAG(2): the default of 5, another value, one that cuts off
// every difference (0.4), or one that cuts off almost none (100).
void space(model::Modules& m, int sample, std::mt19937& rng) {
    auto& c3 = m.swcomm3;
    auto& b = m.swanbraggscat;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> points(2, 65);
    const auto spacing = [&]() { return 0.5F * math::pow(40.F, unit(rng)); };
    b.mkbx = points(rng);
    b.mkby = sample % 2 == 0 ? b.mkbx : points(rng);
    b.dkbx = c3.pi2 / (spacing() * static_cast<float>(b.mkbx));
    b.dkby = c3.pi2 / (spacing() * static_cast<float>(b.mkby));
    const std::array<float, 4> cutoffs{5.F, 1.F + 19.F * unit(rng), 0.4F, 100.F};
    c3.pbrag(2) = cutoffs.at(static_cast<std::size_t>(sample % 4));
}

// FB(MKBX,MKBY,MCGRD) with a spectrum of its kind at each point.
void spectra(model::Modules& m, int sample, std::mt19937& rng) {
    auto& b = m.swanbraggscat;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> ix(1, b.mkbx);
    std::uniform_int_distribution<int> iy(1, b.mkby);
    b.fb.allocate({b.mkbx, b.mkby, m.swcomm3.mcgrd});
    for (int ip = 1; ip <= m.swcomm3.mcgrd; ++ip) {
        const Bottom kind = bottom_kind(ip, sample);
        for (int jk = 1; jk <= b.mkby; ++jk) {
            for (int ik = 1; ik <= b.mkbx; ++ik) {
                float value = density(rng);
                if (kind == Bottom::kFlat) {
                    value = 0.F;
                } else if (kind == Bottom::kThreshold || kind == Bottom::kAbove) {
                    value = 1.E-6F * unit(rng);
                } else if (kind == Bottom::kNegative) {
                    value = -value;
                }
                b.fb(ik, jk, ip) = value;
            }
        }
        if (kind == Bottom::kThreshold) {
            b.fb(ix(rng), iy(rng), ip) = 1.E-6F;
        } else if (kind == Bottom::kAbove) {
            b.fb(ix(rng), iy(rng), ip) = std::nextafter(1.E-6F, 1.F);
        } else if (kind == Bottom::kNaN) {
            b.fb(b.mkbx, b.mkby, ip) = differential::kNaN;
        }
    }
}

// DEP2(MCGRD): every third point in a sample dry, at or below DEPMIN, and the
// others from 0.5 to 1000 m, more of them shallow. The dry points fall on
// each kind of bottom spectrum over the samples.
bool dry_point(int ip, int sample) {
    return (ip + 2 * sample) % 3 == 0;
}

std::vector<float> depths(int sample, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::array<float, 3> dry{0.01F, kDepmin, 0.F};
    std::vector<float> dep2;
    for (int ip = 1; ip <= kPoints; ++ip) {
        if (dry_point(ip, sample)) {
            dep2.push_back(dry.at(static_cast<std::size_t>((ip + sample) % 3)));
        } else {
            dep2.push_back(0.5F * math::pow(2000.F, unit(rng) * unit(rng)));
        }
    }
    return dep2;
}

// What the samples cover, which the test checks.
struct Coverage {
    int skipped = 0;  // points SWFBXY skips for a flat bottom spectrum
    int dry = 0;  // points with a spectrum that it skips for their depth
    int scattered = 0;  // points where FBDXY isn't all zero
    int muddy = 0;  // of them, points with KSCIP2's wave numbers
    int reallocated = 0;  // samples in which FBDXY was allocated before
};

bool zero_at(const model::Modules& m, int ic) {
    const auto& fbdxy = m.swanbraggscat.fbdxy;
    for (int is = 1; is <= m.swcomm3.msc; ++is) {
        for (int id = 1; id <= m.swcomm3.mdc; ++id) {
            for (int ida = 1; ida <= m.swcomm3.mdc; ++ida) {
                if (fbdxy(ida, id, is, ic) != 0.F) {
                    return false;
                }
            }
        }
    }
    return true;
}

TEST(Swfbxy, MatchesReference) {
    std::mt19937 rng(1931);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    Coverage covered;
    for (const GridSpec& spec : kGrids) {
        for (int sample = 0; sample < kSamples; ++sample) {
            model::Modules m{};
            fortran::Io io;
            const test::SpectralGrid grid =
                test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
            auto& c3 = m.swcomm3;
            c3.mcgrd = kPoints;
            c3.depmin = kDepmin;
            // TRACE's call, with ITRACE 0, writes nothing.
            m.ocpcomm4.ltrace = sample % 5 == 1;
            space(m, sample, rng);
            spectra(m, sample, rng);
            const std::vector<float> dep2 = depths(sample, rng);

            // Mud in two of three samples, the layer uniform or varying,
            // with points where it is thinner than KSCIP2's 1E-5 m.
            const bool mud = sample % 3 != 0;
            c3.imud = mud ? 1 : 0;
            c3.pmud(1) = sample % 6 == 1 ? 1.E-6F : 0.4F;
            c3.pmud(2) = 1300.F;
            c3.pmud(3) = 0.0076F;
            c3.pmud(4) = 1025.F;
            c3.pmud(5) = 1.3E-6F;
            m.swcomm2.varmud = sample % 2 == 1;
            std::vector<float> mudl2(kPoints);
            for (std::size_t ip = 0; ip < mudl2.size(); ++ip) {
                mudl2[ip] = ip % 4 == 1 ? 0.F : 1.5F * unit(rng);
            }

            const bool allocated = sample % 4 == 2;
            if (allocated) {
                m.swanbraggscat.fbdxy.allocate({spec.mdc, spec.mdc, spec.msc, kPoints}, -1.F);
                ++covered.reallocated;
            }

            differential::store(m);
            swfbxy(m, io, dep2.data(), mudl2.data(), grid.spcsig.data(), grid.spcdir.data());
            __swanbraggscat_MOD_swfbxy(dep2.data(), mudl2.data(), grid.spcsig.data(),
                                       grid.spcdir.data());
            model::Modules after{};
            differential::load(after);
            const auto where = testing::Message()
                               << "grid " << spec.mdc << "x" << spec.msc << ", sample " << sample
                               << ", MKBX " << m.swanbraggscat.mkbx << ", MKBY "
                               << m.swanbraggscat.mkby << ", cutoff " << c3.pbrag(2);
            EXPECT_TRUE(differential::differences(m, after).empty()) << where;

            for (int ic = 1; ic <= kPoints; ++ic) {
                const Bottom kind = bottom_kind(ic, sample);
                const bool flat = kind == Bottom::kFlat || kind == Bottom::kThreshold;
                const bool zero = zero_at(after, ic);
                if (flat) {
                    covered.skipped += zero ? 1 : 0;
                } else if (dry_point(ic, sample)) {
                    covered.dry += zero ? 1 : 0;
                } else if (!zero) {
                    ++covered.scattered;
                    covered.muddy += mud ? 1 : 0;
                }
            }
        }
    }
    // Every skip happens, and most other points scatter, with mud and without.
    EXPECT_GT(covered.skipped, 40);
    EXPECT_GT(covered.dry, 30);
    EXPECT_GT(covered.scattered, 60);
    EXPECT_GT(covered.muddy, 30);
    EXPECT_GT(covered.scattered - covered.muddy, 15);
    EXPECT_EQ(covered.reallocated, 6);
}

}  // namespace
}  // namespace barracuda::swan
