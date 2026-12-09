// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWLTA, SWFTIM and SWDNCTA against the reference: the triad interactions
// with the coupling coefficients and interpolation weights of the reference
// FAC3WW. The LTA with and without the third harmonic (ITRIAD 1 and 11), the
// SPB and FTIM full triad models (ITRIAD 2 and 3) and the distributed
// noncollinear approximation (ITRIAD 5), each with SWAN's defaults and other
// cut-off frequencies, directional integration widths DINT (the whole
// spectrum, one direction or a window) and powers P; JONSWAP-like seas at
// depths from 0.5 to 1000 m on the full circle and on sectors that start at
// negative and positive directions; Ursell numbers below, at and above the
// threshold URSLIM; biphases from -pi/2 to zero; empty bins; the sweep ranges
// SWPSEL makes; and the test point output.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swdncta.hpp"
#include "physics/swftim.hpp"
#include "physics/swlta.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" {
void fac3ww_(const float* dep, const float* spcsig);
void swlta_(const float* ac2, const float* dep2, const float* cgo, const float* spcsig,
            float* imatra, float* imatda, float* redc0, float* redc1, const int* iddlow,
            const int* iddtop, const int* isstop, const int* idcmin, const int* idcmax,
            const float* smebrk, float* pltri, const float* ursell, const float* biphas,
            const float* qtl2);
void swdncta_(const float* ac2, const float* dep2, const float* cgo, const float* spcsig,
              const float* spcdir, const float* kwave, float* imatra, float* imatda, float* redc0,
              float* redc1, const int* iddlow, const int* iddtop, const int* isstop,
              const int* idcmin, const int* idcmax, const float* etot, const float* sigm,
              float* pltri, const float* ursell, const float* biphas, const float* qtl1,
              const float* qtl2);
void swftim_(const float* ac2, const float* spcsig, float* imatra, float* imatda, float* redc0,
             float* redc1, const int* iddlow, const int* iddtop, const int* isstop,
             const int* idcmin, const int* idcmax, float* pltri, const float* ursell,
             const float* biphas, const float* qtl1, const float* qtl2);
}

namespace barracuda::swan {
namespace {

// mdc directions over the full circle, or mdc intervals over the sector from
// dir1 to dir2 (degrees), and msc frequencies from flow to fhigh (Hz).
struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
    bool fulcir = true;
    float dir1 = 0.F;
    float dir2 = 0.F;
};
constexpr GridSpec kGrids[] = {
    {36, 40, 0.04F, 1.F}, {24, 30, 0.05F, 0.6F}, {18, 30, 0.05F, 0.8F, false, -45.F, 135.F}};
// SWDNCTA costs MDC**2 MSC**2 operations per direction swept. On both sectors
// the last direction maps exactly onto IDP = MDC-1.
constexpr GridSpec kSmallGrids[] = {{24, 24, 0.05F, 0.6F},
                                    {12, 20, 0.05F, 0.5F, false, -90.F, 30.F},
                                    {16, 24, 0.04F, 0.6F, false, 15.F, 195.F}};
constexpr int kMcgrd = 4;
// DEP2(MCGRD); grid point 1 is SWAN's dummy point, never the current one.
using Depths = std::array<float, kMcgrd>;
constexpr Depths kDepths[] = {{{3.F, 0.5F, 5.F, 50.F}}, {{3.F, 1000.F, 2.F, 15.F}}};
constexpr float kDints[] = {-1.F, 0.F, 30.F, 60.F, 120.F};
constexpr int kNptst = 3;
constexpr std::size_t kMreds = model::Swcomm3::mreds;
constexpr std::size_t kMicmax = model::Swcomm3::micmax;

test::SpectralGrid triad_grid(model::Modules& m, const GridSpec& spec) {
    const test::SpectralGrid grid =
        spec.fulcir
            ? test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh)
            : test::sector_grid(m, spec.mdc, spec.msc, spec.dir1, spec.dir2, spec.flow, spec.fhigh);
    m.swcomm3.mcgrd = kMcgrd;
    m.swcomm3.depmin = 0.05F;
    m.swcomm4.nptst = kNptst;
    return grid;
}

// SWINIT's triad coefficients, the command TRIAD with formulation itriad
// and its defaults, and the transfer function SWAN then picks for TCOEF:
// Madsen and Sorensen for ITRIAD 2 and 11, QuadWave otherwise.
void set_triad(model::Modules& m, int itriad) {
    auto& c3 = m.swcomm3;
    c3.ptriad(2) = 2.5F;
    c3.ptriad(3) = 10.F;
    c3.ptriad(4) = 0.63F;
    c3.ptriad(5) = 0.1F;
    c3.ptriad(6) = 0.95F;
    c3.ptriad(7) = 0.F;
    c3.ptriad(8) = 60.F;
    c3.itriad = itriad;
    if (itriad == 1) {
        c3.ptriad(1) = 1.F;
        c3.ptriad(2) = -1.F;
        c3.ptriad(8) = 60.F;
    } else if (itriad == 2) {
        c3.ptriad(1) = 0.9F;
        c3.ptriad(6) = 0.95F;
        c3.ptriad(7) = 0.F;
        c3.ptriad(8) = -1.F;
    } else if (itriad == 3) {
        c3.ptriad(1) = 1.F;
        c3.ptriad(8) = -1.F;
    } else if (itriad == 5) {
        c3.ptriad(1) = 4.4F;
        c3.ptriad(2) = 4.F / 3.F;
    } else if (itriad == 11) {
        c3.ptriad(1) = 0.05F;
        c3.ptriad(2) = 2.5F;
        c3.ptriad(8) = 0.F;
    }
    m.m_snl3.tcoll = itriad != 5;
    c3.ptriad(10) = itriad == 2 || itriad == 11 ? 2.F : 4.F;
}

// The next of TCOEF's transfer functions ITRF = PTRIAD(10): classic and
// deterministic Boussinesq, Bredmose and QuadWave.
void next_transfer(model::Modules& m, int& combination) {
    m.swcomm3.ptriad(10) = static_cast<float>(1 + (combination % 4));
    ++combination;
}

// SWMAIN's QTRI1 and QTRI2 for the triad formulation in m, filled by the
// reference FAC3WW for the depths dep2, which for ITRIAD 1 and 11 also sets
// the interpolation indices and weights ISP to WISM1.
void fac3ww(model::Modules& m, const test::SpectralGrid& grid, const Depths& dep2) {
    auto& s3 = m.m_snl3;
    const int msc = grid.msc;
    const int itriad = m.swcomm3.itriad;
    if (itriad == 1 || itriad == 11) {
        s3.msc4d = msc;
        s3.qtri1.allocate({0, 0});
        s3.qtri2.allocate({msc, kMcgrd, 2});
    } else if (itriad == 2 || itriad == 3) {
        s3.msc4d = (msc * msc) + (msc * (msc - 1) / 2);
        s3.qtri1.allocate({s3.msc4d, 2});
        s3.qtri2.allocate({s3.msc4d, kMcgrd, 4});
    } else {
        s3.msc4d = s3.tcoll ? msc * (msc - 1) / 2 : msc * msc;
        s3.qtri1.allocate({s3.msc4d, 2});
        s3.qtri2.allocate({s3.msc4d, kMcgrd, 2});
    }
    differential::store(m);
    fac3ww_(dep2.data(), grid.spcsig.data());
    differential::load(m);
}

// SOURCE's QTL1 = QTRI1 and QTL2 = QTRI2(:,KCGRD(1),:).
std::vector<float> qtl1(const model::Modules& m) {
    const auto& s3 = m.m_snl3;
    std::vector<float> result;
    for (int k = 1; k <= 2; ++k) {
        for (int j = 1; j <= s3.msc4d; ++j) {
            result.push_back(s3.qtri1(j, k));
        }
    }
    return result;
}

std::vector<float> qtl2(const model::Modules& m) {
    const auto& s3 = m.m_snl3;
    const int kcgrd = m.swcomm3.kcgrd(1);
    std::vector<float> result;
    for (int k = 1; k <= s3.qtri2.ubound(2); ++k) {
        for (int j = 1; j <= s3.msc4d; ++j) {
            result.push_back(s3.qtri2(j, kcgrd, k));
        }
    }
    return result;
}

// The module variables that vary between samples: the current grid point
// KCGRD(1), and TESTFL with the test point IPTST, which samples 1, 4, 7, ...
// leave off.
void vary(model::Modules& m, int sample, std::mt19937& rng) {
    std::uniform_int_distribution<int> point(2, kMcgrd);
    std::uniform_int_distribution<int> test_point(1, kNptst);
    m.swcomm3.kcgrd(1) = point(rng);
    m.swcomm4.testfl = sample % 3 != 1;
    m.swcomm4.iptst = test_point(rng);
}

// AC2(MDC,MSC,MCGRD) with a JONSWAP-like sea limited by the depth at each grid
// point and some empty bins at the current one; URSELL(MCGRD) below, at or
// above URSLIM = PTRIAD(5) there; BIPHAS(MCGRD) from -pi/2 to zero; and the
// total energy ETOT and mean frequency SIGM (SOURCE's SMEBRK) at the current
// point.
struct Sea {
    std::vector<float> ac2;
    std::vector<float> ursell;
    std::vector<float> biphas;
    float etot = 0.F;
    float sigm = 0.F;
};

Sea sea(const model::Modules& m, const test::SpectralGrid& grid, const Depths& dep2, int sample,
        std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto& c3 = m.swcomm3;
    const float width = c3.fulcir ? c3.pi2 : c3.spdir2 - c3.spdir1;
    Sea result;
    for (int ic = 1; ic <= c3.mcgrd; ++ic) {
        const float d = dep2[static_cast<std::size_t>(ic - 1)];
        const float hs = std::min(0.05F + 8.F * unit(rng) * unit(rng), 0.6F * d);
        const float fp = 0.06F + 0.24F * unit(rng);
        const float dir = c3.spdir1 + width * unit(rng);
        const std::vector<float> spectrum =
            test::jonswap(m, grid, hs, fp, dir, 1.F + 9.F * unit(rng), rng);
        result.ac2.insert(result.ac2.end(), spectrum.begin(), spectrum.end());
        result.ursell.push_back(2.F * unit(rng));
        result.biphas.push_back(-0.5F * c3.pi * unit(rng));
    }
    const int kc = c3.kcgrd(1);
    const auto here = static_cast<std::size_t>(kc - 1);
    const int urslim = sample % 4;
    if (urslim == 0) {
        result.ursell[here] = c3.ptriad(5) * unit(rng);
    } else if (urslim == 1) {
        result.ursell[here] = c3.ptriad(5);
    } else {
        result.ursell[here] = c3.ptriad(5) + 2.F * unit(rng);
    }
    if (sample % 8 == 3) {
        result.biphas[here] = 0.F;
    }
    const auto bins = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc);
    const std::size_t offset = here * bins;
    if (sample % 3 == 2) {
        for (std::size_t i = 0; i < bins; ++i) {
            if (unit(rng) < 0.03F) {
                result.ac2[offset + i] = 0.F;
            }
        }
    }
    double etot = 0.;
    double first = 0.;
    for (int is = 1; is <= grid.msc; ++is) {
        const auto sigma = static_cast<double>(grid.sigma(is));
        for (int id = 1; id <= grid.mdc; ++id) {
            const std::size_t i =
                static_cast<std::size_t>(id - 1) +
                (static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(is - 1));
            const double e = static_cast<double>(result.ac2[offset + i]) * sigma * sigma *
                             static_cast<double>(c3.frintf) * static_cast<double>(c3.ddir);
            etot += e;
            first += e * sigma;
        }
    }
    result.etot = static_cast<float>(etot);
    result.sigm = static_cast<float>(first / etot);
    // A NaN density in every fourth sample, after the totals: the MAX
    // limits on the transfer and on the density it is divided by drop it.
    if (sample % 4 == 3) {
        result.ac2[offset + (bins / 2)] = differential::kNaN;
    }
    return result;
}

// CGO(MSC,MICMAX) and KWAVE(MSC,MICMAX) with the group velocities and wave
// numbers at the current point in the first column and noise in the others.
struct Waves {
    std::vector<float> cgo;
    std::vector<float> kwave;
};

Waves waves(model::Modules& m, fortran::Io& io, const test::SpectralGrid& grid, float depth,
            std::mt19937& rng) {
    const auto msc = static_cast<std::size_t>(grid.msc);
    const test::Dispersion here = test::dispersion(m, io, grid, {depth});
    Waves result{test::uniform(rng, msc * kMicmax, 0.F, 20.F),
                 test::uniform(rng, msc * kMicmax, 0.F, 20.F)};
    std::copy(here.cgo.begin(), here.cgo.end(), result.cgo.begin());
    std::copy(here.kwave.begin(), here.kwave.end(), result.kwave.begin());
    return result;
}

// IMATRA(MDC,MSC), IMATDA(MDC,MSC), REDC0(MDC,MSC,MREDS), REDC1(MDC,MSC,MREDS)
// and PLTRI(MDC,MSC,NPTST), which the routines only set, with NaN to tell
// which elements they set.
struct Equations {
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> redc0;
    std::vector<float> redc1;
    std::vector<float> pltri;
};

Equations equations(std::mt19937& rng, const test::SpectralGrid& grid) {
    const auto n = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc);
    return {test::uniform(rng, n, -1.E-3F, 1.E-3F), test::uniform(rng, n, 0.F, 1.E-3F),
            test::uniform(rng, n * kMreds, 0.F, 1.E-3F),
            test::uniform(rng, n * kMreds, 0.F, 1.E-3F),
            std::vector<float>(n * static_cast<std::size_t>(kNptst),
                               std::numeric_limits<float>::quiet_NaN())};
}

void expect_same(const Equations& port, const Equations& ref, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "") << "IMATRA, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "") << "IMATDA, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.redc0, ref.redc0), "") << "REDC0, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.redc1, ref.redc1), "") << "REDC1, " << where;
    EXPECT_EQ(differential::mismatches<float>(port.pltri, ref.pltri), "") << "PLTRI, " << where;
}

void expect_modules_unchanged(const model::Modules& m, const testing::Message& where) {
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty()) << where;
}

// The signs of the source terms the test point output holds.
struct Signs {
    int positive = 0;
    int negative = 0;

    void count(const Equations& e) {
        for (const float stri : e.pltri) {
            positive += stri > 0.F ? 1 : 0;
            negative += stri < 0.F ? 1 : 0;
        }
    }
};

// Sweep ranges as SWPSEL makes them, for which SWLTA and SWFTIM stay within
// AC2 with a window of dint degrees (negative for none): on the full circle
// they read direction MOD(II-IDW-1+MDC,MDC)+1 of the window around II, which
// is out of bounds below II-IDW = 1-MDC.
test::Directions sweep(const model::Modules& m, float dint, int sample, std::mt19937& rng) {
    const auto& c3 = m.swcomm3;
    const int reach =
        dint < 0.F ? 0 : static_cast<int>((dint * c3.pi / 180.F) / (2.F * c3.ddir)) + 1;
    test::Directions dirs;
    do {
        dirs = test::directions(c3.mdc, c3.msc, sample % 5, rng, c3.fulcir);
    } while (dirs.iddlow > dirs.iddtop || (c3.fulcir && dirs.iddlow - reach < 1 - c3.mdc));
    return dirs;
}

TEST(Swlta, MatchesReference) {
    std::mt19937 rng(3711);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    constexpr int kSamples = 8;
    Signs signs;
    int combination = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = triad_grid(m, spec);
        std::uniform_int_distribution<int> stop(1, grid.msc);
        for (const int itriad : {1, 11}) {
            for (const float cutfr : {-1.F, 2.5F, 1.2F}) {
                for (const float dint : kDints) {
                    set_triad(m, itriad);
                    m.swcomm3.ptriad(2) = cutfr;
                    m.swcomm3.ptriad(8) = dint;
                    next_transfer(m, combination);
                    for (const Depths& dep2 : kDepths) {
                        fac3ww(m, grid, dep2);
                        for (int sample = 0; sample < kSamples; ++sample) {
                            vary(m, sample, rng);
                            const float depth =
                                dep2[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)];
                            const Sea s = sea(m, grid, dep2, sample, rng);
                            const Waves w = waves(m, io, grid, depth, rng);
                            const std::vector<float> q2 = qtl2(m);
                            const test::Directions dirs = sweep(m, dint, sample, rng);
                            const test::Sweep& sw = dirs.sweep;
                            const int isstop = stop(rng);
                            Equations port = equations(rng, grid);
                            Equations ref = port;

                            differential::store(m);
                            swlta(m, io, s.ac2.data(), dep2.data(), w.cgo.data(),
                                  grid.spcsig.data(), port.imatra.data(), port.imatda.data(),
                                  port.redc0.data(), port.redc1.data(), dirs.iddlow, dirs.iddtop,
                                  isstop, sw.idcmin.data(), sw.idcmax.data(), s.sigm,
                                  port.pltri.data(), s.ursell.data(), s.biphas.data(), q2.data());
                            swlta_(s.ac2.data(), dep2.data(), w.cgo.data(), grid.spcsig.data(),
                                   ref.imatra.data(), ref.imatda.data(), ref.redc0.data(),
                                   ref.redc1.data(), &dirs.iddlow, &dirs.iddtop, &isstop,
                                   sw.idcmin.data(), sw.idcmax.data(), &s.sigm, ref.pltri.data(),
                                   s.ursell.data(), s.biphas.data(), q2.data());

                            const auto where =
                                testing::Message()
                                << "grid " << grid.mdc << "x" << grid.msc << ", ITRIAD " << itriad
                                << ", ITRF " << m.swcomm3.ptriad(10) << ", CUTFR " << cutfr
                                << ", DINT " << dint << ", depth " << depth << ", sample " << sample
                                << ", IDDLOW " << dirs.iddlow << ", IDDTOP " << dirs.iddtop;
                            expect_same(port, ref, where);
                            expect_modules_unchanged(m, where);
                            signs.count(port);
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(signs.positive, 2500);
    EXPECT_GT(signs.negative, 7000);
}

TEST(Swftim, MatchesReference) {
    std::mt19937 rng(4931);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    constexpr int kSamples = 6;
    Signs signs;
    int combination = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = triad_grid(m, spec);
        std::uniform_int_distribution<int> stop(1, grid.msc);
        for (const int itriad : {2, 3}) {
            for (const float dint : kDints) {
                set_triad(m, itriad);
                m.swcomm3.ptriad(8) = dint;
                next_transfer(m, combination);
                for (const Depths& dep2 : kDepths) {
                    fac3ww(m, grid, dep2);
                    const std::vector<float> q1 = qtl1(m);
                    for (int sample = 0; sample < kSamples; ++sample) {
                        vary(m, sample, rng);
                        const float depth = dep2[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)];
                        const Sea s = sea(m, grid, dep2, sample, rng);
                        const std::vector<float> q2 = qtl2(m);
                        const test::Directions dirs = sweep(m, dint, sample, rng);
                        const test::Sweep& sw = dirs.sweep;
                        const int isstop = stop(rng);
                        Equations port = equations(rng, grid);
                        Equations ref = port;

                        differential::store(m);
                        swftim(m, io, s.ac2.data(), grid.spcsig.data(), port.imatra.data(),
                               port.imatda.data(), port.redc0.data(), port.redc1.data(),
                               dirs.iddlow, dirs.iddtop, isstop, sw.idcmin.data(), sw.idcmax.data(),
                               port.pltri.data(), s.ursell.data(), s.biphas.data(), q1.data(),
                               q2.data());
                        swftim_(s.ac2.data(), grid.spcsig.data(), ref.imatra.data(),
                                ref.imatda.data(), ref.redc0.data(), ref.redc1.data(), &dirs.iddlow,
                                &dirs.iddtop, &isstop, sw.idcmin.data(), sw.idcmax.data(),
                                ref.pltri.data(), s.ursell.data(), s.biphas.data(), q1.data(),
                                q2.data());

                        const auto where = testing::Message()
                                           << "grid " << grid.mdc << "x" << grid.msc << ", ITRIAD "
                                           << itriad << ", ITRF " << m.swcomm3.ptriad(10)
                                           << ", DINT " << dint << ", depth " << depth
                                           << ", sample " << sample << ", IDDLOW " << dirs.iddlow
                                           << ", IDDTOP " << dirs.iddtop;
                        expect_same(port, ref, where);
                        expect_modules_unchanged(m, where);
                        signs.count(port);
                    }
                }
            }
        }
    }
    EXPECT_GT(signs.positive, 10000);
    EXPECT_GT(signs.negative, 8000);
}

TEST(Swdncta, MatchesReference) {
    std::mt19937 rng(4408);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    constexpr int kSamples = 4;
    Signs signs;
    for (const GridSpec& spec : kSmallGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = triad_grid(m, spec);
        std::uniform_int_distribution<int> stop(1, grid.msc);
        for (const float p : {4.F / 3.F, 1.F, 5.F / 3.F}) {
            set_triad(m, 5);
            m.swcomm3.ptriad(2) = p;
            for (const Depths& dep2 : kDepths) {
                fac3ww(m, grid, dep2);
                const std::vector<float> q1 = qtl1(m);
                for (int sample = 0; sample < kSamples; ++sample) {
                    vary(m, sample, rng);
                    const float depth = dep2[static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1)];
                    const Sea s = sea(m, grid, dep2, sample, rng);
                    const Waves w = waves(m, io, grid, depth, rng);
                    const std::vector<float> q2 = qtl2(m);
                    const test::Directions dirs = sweep(m, -1.F, sample, rng);
                    const test::Sweep& sw = dirs.sweep;
                    const int isstop = stop(rng);
                    Equations port = equations(rng, grid);
                    Equations ref = port;

                    differential::store(m);
                    swdncta(m, io, s.ac2.data(), dep2.data(), w.cgo.data(), grid.spcsig.data(),
                            grid.spcdir.data(), w.kwave.data(), port.imatra.data(),
                            port.imatda.data(), port.redc0.data(), port.redc1.data(), dirs.iddlow,
                            dirs.iddtop, isstop, sw.idcmin.data(), sw.idcmax.data(), s.etot, s.sigm,
                            port.pltri.data(), s.ursell.data(), s.biphas.data(), q1.data(),
                            q2.data());
                    swdncta_(s.ac2.data(), dep2.data(), w.cgo.data(), grid.spcsig.data(),
                             grid.spcdir.data(), w.kwave.data(), ref.imatra.data(),
                             ref.imatda.data(), ref.redc0.data(), ref.redc1.data(), &dirs.iddlow,
                             &dirs.iddtop, &isstop, sw.idcmin.data(), sw.idcmax.data(), &s.etot,
                             &s.sigm, ref.pltri.data(), s.ursell.data(), s.biphas.data(), q1.data(),
                             q2.data());

                    const auto where = testing::Message()
                                       << "grid " << grid.mdc << "x" << grid.msc << ", P " << p
                                       << ", depth " << depth << ", sample " << sample
                                       << ", IDDLOW " << dirs.iddlow << ", IDDTOP " << dirs.iddtop;
                    expect_same(port, ref, where);
                    expect_modules_unchanged(m, where);
                    signs.count(port);
                }
            }
        }
    }
    EXPECT_GT(signs.positive, 300);
    EXPECT_GT(signs.negative, 60);
}

}  // namespace
}  // namespace barracuda::swan
