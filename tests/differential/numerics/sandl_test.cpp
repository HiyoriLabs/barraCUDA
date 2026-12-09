// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SANDL against the reference, in Cartesian and spherical coordinates, with
// and without the anti-garden-sprinkler diffusion (WAVAGE), with the old
// action density from AC2 (ITERMX 1) or AC1, over direction ranges that may
// wrap around the circle or be empty, up to the first, the last or another
// frequency. The matrices start from zero or from earlier terms. The
// Courant number of the fastest waves stays at or below 10, the limit of
// the warning, and is exactly 10 in one sample of each configuration. One
// sample of each configuration writes the test output of TESTFL at ITEST
// 150.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/sandl.hpp"
#include "output/writers.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void sandl_(const int* isstop, const int* idcmin, const int* idcmax, const float* cgo,
                       const float* cax, const float* cay, const float* ac2, const float* ac1,
                       float* imatra, float* imatda, const float* rdx, const float* rdy,
                       const float* cax1, const float* cay1, const float* spcdir, float* trac0,
                       float* trac1);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imatra, imatda, trac0, trac1;
};

TEST(Sandl, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c3.mdc = 36;
    c3.msc = 12;
    c3.mcgrd = 16;
    c3.ddir = 6.2831855F / 36.F;
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(48, "sandl_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 48;
    m.ocpcomm4.prtest = 48;
    int printed = 0;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    // Mostly in (0, 1], but sometimes exactly 0 or 1.
    const auto fraction = [&] {
        const float u = unit(rng);
        return u < 0.125F ? 0.F : (u < 0.25F ? 1.F : u);
    };
    // The inverse of a spacing between 1 and 10 km, of either sign.
    const auto inverse_spacing = [&] {
        return (unit(rng) < 0.5F ? -1.F : 1.F) * uniform(1.E-4F, 1.E-3F);
    };
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const int mdc = c3.mdc;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto bins = static_cast<std::size_t>(mdc) * msc;
    std::vector<float> cax(bins * micmax), cay(bins * micmax);
    std::vector<float> cax1(bins * micmax), cay1(bins * micmax);
    for (std::size_t i = 0; i < cax.size(); ++i) {
        cax[i] = uniform(-15.F, 15.F);
        cay[i] = uniform(-15.F, 15.F);
        cax1[i] = uniform(-15.F, 15.F);
        cay1[i] = uniform(-15.F, 15.F);
    }
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> ac2(bins * mcgrd), ac1(bins * mcgrd);
    for (std::size_t i = 0; i < ac2.size(); ++i) {
        ac2[i] = fraction();
        ac1[i] = fraction();
    }
    // Group velocities up to 20 m/s, equal at some neighbouring frequencies.
    std::vector<float> cgo(msc * micmax);
    for (std::size_t i = 0; i < cgo.size(); ++i) {
        cgo[i] = i % 5 == 3 ? cgo[i - 1] : uniform(1.F, 20.F);
    }
    // The direction, its cosine and sine, and their products.
    std::vector<float> spcdir(static_cast<std::size_t>(mdc) * 6);
    for (std::size_t id = 0; id < static_cast<std::size_t>(mdc); ++id) {
        const float theta = static_cast<float>(id) * c3.ddir;
        const float cs = std::cos(theta);
        const float sn = std::sin(theta);
        const std::array<float, 6> values{theta, cs, sn, cs * cs, sn * cs, sn * sn};
        for (std::size_t j = 0; j < 6; ++j) {
            spcdir[id + (j * static_cast<std::size_t>(mdc))] = values.at(j);
        }
    }
    std::vector<float> rdx(micmax), rdy(micmax);
    std::vector<int> idcmin(msc), idcmax(msc);

    for (const int kspher : {0, 1}) {
        c4.kspher = kspher;
        for (const float wavage : {0.F, 345600.F}) {
            c4.wavage = wavage;
            for (const int itermx : {1, 2}) {
                c3.itermx = itermx;
                for (int sample = 0; sample < 6; ++sample) {
                    c4.testfl = sample == 1;
                    m.ocpcomm4.itest = c4.testfl ? 150 : 0;
                    for (int ic = 1; ic <= micmax; ++ic) {
                        c3.kcgrd(ic) = point(rng);
                        c3.coslat(ic) = uniform(0.2F, 1.F);
                    }
                    for (std::size_t ic = 0; ic < micmax; ++ic) {
                        rdx[ic] = inverse_spacing();
                        rdy[ic] = inverse_spacing();
                    }
                    // Zero inverse spacings of either sign, as on a grid
                    // aligned with the axes. RDX(1) and RDY(1) are never both
                    // zero, nor RDX(2) and RDY(2), as they set the Courant
                    // number.
                    if (sample == 2) {
                        rdy[0] = 0.F;
                        rdx[1] = -0.F;
                    }
                    m.timecomm.dt = 100.;
                    std::vector<float> cgo_sample = cgo;
                    // A Courant number of exactly 10: 1024 s at 10 m/s over
                    // 1024 m.
                    if (sample == 3) {
                        rdx[0] = 0.0009765625F;
                        rdy[0] = 0.F;
                        rdx[1] = 0.0009765625F;
                        rdy[1] = 0.F;
                        m.timecomm.dt = 1024.;
                        cgo_sample[0] = 10.F;
                    }
                    m.swcomm2.rdtim = 1. / m.timecomm.dt;
                    for (std::size_t is = 0; is < msc; ++is) {
                        idcmin[is] =
                            static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
                        idcmax[is] = idcmin[is] - 1 +
                                     static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                    }
                    // The first and the last frequency are special cases.
                    int isstop = static_cast<int>(rng() % (msc + 1));
                    if (sample == 0) {
                        isstop = static_cast<int>(msc);
                    } else if (sample == 1) {
                        isstop = 1;
                    }
                    // As ACTION leaves them, or with earlier terms.
                    const auto draw = [&](std::size_t size) {
                        std::vector<float> a(size, 0.F);
                        if (sample % 2 == 1) {
                            for (float& x : a) {
                                x = uniform(-1.F, 1.F);
                            }
                        }
                        return a;
                    };
                    const auto trac_size = bins * static_cast<std::size_t>(mtrnp);
                    Matrices port{draw(bins), draw(bins), draw(trac_size), draw(trac_size)};
                    Matrices ref = port;

                    differential::store(m);
                    sandl(m, io, isstop, idcmin.data(), idcmax.data(), cgo_sample.data(),
                          cax.data(), cay.data(), ac2.data(), ac1.data(), port.imatra.data(),
                          port.imatda.data(), rdx.data(), rdy.data(), cax1.data(), cay1.data(),
                          spcdir.data(), port.trac0.data(), port.trac1.data());
                    sandl_(&isstop, idcmin.data(), idcmax.data(), cgo_sample.data(), cax.data(),
                           cay.data(), ac2.data(), ac1.data(), ref.imatra.data(), ref.imatda.data(),
                           rdx.data(), rdy.data(), cax1.data(), cay1.data(), spcdir.data(),
                           ref.trac0.data(), ref.trac1.data());
                    const auto label = ::testing::Message()
                                       << "KSPHER " << kspher << ", WAVAGE " << wavage
                                       << ", ITERMX " << itermx << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                        << "IMATRA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                        << "IMATDA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
                        << "TRAC0, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.trac1, ref.trac1), "")
                        << "TRAC1, " << label;
                    // No warning on either side.
                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty()) << label;
                    EXPECT_EQ(m.ocpcomm4.leverr, 0) << label;
                    const auto [port_text, reference_text] = print.appended();
                    EXPECT_EQ(port_text, reference_text) << label;
                    printed += port_text.empty() ? 0 : 1;
                }
            }
        }
    }
    EXPECT_EQ(printed, 8);
}

// SANDL at no frequency (ISSTOP 0), so that only its warning of a Courant
// number above 10 shows, from the smaller spacing MIN(DXMYU,DYMYU), for which
// the reference's minss returns DYMYU when DXMYU is NaN: with RDX(1) NaN and
// the y spacing short enough, both sides warn. Output goes to fort.33.
struct OverTheLimit {
    std::vector<float> zeros, cgo, spcdir, rdx, rdy, imatra, imatda, trac0, trac1;
    std::vector<int> idcmin, idcmax;
    int isstop = 0;

    void reference() {
        sandl_(&isstop, idcmin.data(), idcmax.data(), cgo.data(), zeros.data(), zeros.data(),
               zeros.data(), zeros.data(), imatra.data(), imatda.data(), rdx.data(), rdy.data(),
               zeros.data(), zeros.data(), spcdir.data(), trac0.data(), trac1.data());
    }

    void port(model::Modules& m, fortran::Io& io) {
        sandl(m, io, isstop, idcmin.data(), idcmax.data(), cgo.data(), zeros.data(), zeros.data(),
              zeros.data(), zeros.data(), imatra.data(), imatda.data(), rdx.data(), rdy.data(),
              zeros.data(), zeros.data(), spcdir.data(), trac0.data(), trac1.data());
    }
};

OverTheLimit over_the_limit(model::Modules& m) {
    auto& c3 = m.swcomm3;
    c3.mdc = 4;
    c3.msc = 3;
    c3.mcgrd = 2;
    c3.ddir = 6.2831855F / 4.F;
    m.ocpcomm4.printf = 33;
    m.ocpcomm4.prtest = 32;
    m.ocpcomm4.screen = 34;
    m.m_parall.iammaster = true;
    m.timecomm.dt = 2048.;
    m.swcomm2.rdtim = 1. / m.timecomm.dt;
    constexpr std::size_t micmax = model::Swcomm3::micmax;
    constexpr std::size_t bins = std::size_t{4} * 3;
    OverTheLimit s{.zeros = std::vector<float>(bins * micmax, 0.F),
                   .cgo = std::vector<float>(3 * micmax, 10.F),
                   .spcdir = std::vector<float>(std::size_t{4} * 6, 0.F),
                   // DX1DUM NaN, DXMYU NaN, and DYMYU 1024 m: a Courant number of 20.
                   .rdx = std::vector<float>(micmax, 0.0009765625F),
                   .rdy = std::vector<float>(micmax, 0.F),
                   .imatra = std::vector<float>(bins, 0.F),
                   .imatda = std::vector<float>(bins, 0.F),
                   .trac0 = std::vector<float>(bins * model::Swcomm3::mtrnp, 0.F),
                   .trac1 = std::vector<float>(bins * model::Swcomm3::mtrnp, 0.F),
                   .idcmin = std::vector<int>(3, 1),
                   .idcmax = std::vector<int>(3, 4)};
    s.rdx[0] = differential::kNaN;
    return s;
}

TEST(Sandl, WarnsPastANaNSpacing) {
    model::Modules m{};
    OverTheLimit s = over_the_limit(m);
    model::Modules after{};
    const auto written = testing::compare_writers(
        "nan",
        [&] {
            differential::store(m);
            s.reference();
            differential::load(after);
        },
        [&](fortran::Io& io) { s.port(m, io); },
        [&] { return testing::joined(differential::differences(m, after)); });
    EXPECT_EQ(written.differences, "");
    EXPECT_TRUE(written.files.contains("fort.33"));
}

// The warning goes out once a process, whether SANDL gives it or the CUDA
// backend does after a sweep, through sandl_courant_warning: here the backend
// first, then SANDL and the backend again over the limit, against two calls of
// the reference's SANDL, which warns at the first.
TEST(Sandl, WarnsOnceWithTheCudaBackend) {
    model::Modules m{};
    OverTheLimit s = over_the_limit(m);
    model::Modules after{};
    const auto written = testing::compare_writers(
        "backend",
        [&] {
            differential::store(m);
            s.reference();
            s.reference();
            differential::load(after);
        },
        [&](fortran::Io& io) {
            sandl_courant_warning(m, io);
            s.port(m, io);
            sandl_courant_warning(m, io);
        },
        [&] { return testing::joined(differential::differences(m, after)); });
    EXPECT_EQ(written.differences, "");
    EXPECT_TRUE(written.files.contains("fort.33"));
}

// Where the two operands of a sum are NaNs of opposite signs, x86 keeps the one
// in the destination register, so the port keeps the reference's NaN only
// while GCC compiles its statements as it does SWAN's. Here the matrices hold
// +NaN, and the velocities and action densities -NaN, so that the sums into
// IMATRA, IMATDA and TRAC0 each meet two, with and without GSE's wave age,
// with the old action density from AC2 or AC1, in Cartesian and spherical
// coordinates. TRAC1's sum keeps FXY1's NaN, as SANDL says at that statement.
TEST(Sandl, KeepsTheReferencesNaNWhereTwoMeet) {
#ifdef BARRACUDA_INSTRUMENTED
    GTEST_SKIP() << "Instrumentation changes how GCC compiles the port's statements.";
#endif
    model::Modules m{};
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c3.mdc = 36;
    c3.msc = 12;
    c3.mcgrd = 16;
    c3.ddir = 6.2831855F / 36.F;
    for (int ic = 1; ic <= model::Swcomm3::micmax; ++ic) {
        c3.kcgrd(ic) = ic + 1;
        c3.coslat(ic) = 0.75F;
    }
    m.timecomm.dt = 100.;
    m.swcomm2.rdtim = 1. / m.timecomm.dt;
    fortran::Io io;

    const float plus = std::bit_cast<float>(0x7FC00000U);
    const float minus = std::bit_cast<float>(0xFFC00000U);
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto bins = static_cast<std::size_t>(c3.mdc) * msc;
    const std::vector<float> cax(bins * micmax, minus);
    const std::vector<float> cay(bins * micmax, minus);
    const std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd), minus);
    const std::vector<float> ac1(ac2.size(), minus);
    // Courant numbers well under 10, so that neither side warns.
    const std::vector<float> cgo(msc * micmax, 5.F);
    const std::vector<float> spcdir(bins * 6, 0.5F);
    const std::vector<float> rdx(micmax, 0.01F);
    const std::vector<float> rdy(micmax, 0.02F);
    const std::vector<int> idcmin(msc, 1);
    const std::vector<int> idcmax(msc, c3.mdc);
    const int isstop = c3.msc;

    for (const int kspher : {0, 1}) {
        c4.kspher = kspher;
        for (const float wavage : {0.F, 345600.F}) {
            c4.wavage = wavage;
            for (const int itermx : {1, 2}) {
                c3.itermx = itermx;
                const auto trac_size = bins * static_cast<std::size_t>(mtrnp);
                Matrices port{std::vector<float>(bins, plus), std::vector<float>(bins, plus),
                              std::vector<float>(trac_size, plus),
                              std::vector<float>(trac_size, plus)};
                Matrices ref = port;
                differential::store(m);
                sandl(m, io, isstop, idcmin.data(), idcmax.data(), cgo.data(), cax.data(),
                      cay.data(), ac2.data(), ac1.data(), port.imatra.data(), port.imatda.data(),
                      rdx.data(), rdy.data(), cax.data(), cay.data(), spcdir.data(),
                      port.trac0.data(), port.trac1.data());
                sandl_(&isstop, idcmin.data(), idcmax.data(), cgo.data(), cax.data(), cay.data(),
                       ac2.data(), ac1.data(), ref.imatra.data(), ref.imatda.data(), rdx.data(),
                       rdy.data(), cax.data(), cay.data(), spcdir.data(), ref.trac0.data(),
                       ref.trac1.data());
                const auto label = ::testing::Message() << "KSPHER " << kspher << ", WAVAGE "
                                                        << wavage << ", ITERMX " << itermx;
                EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                    << "IMATRA, " << label;
                EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                    << "IMATDA, " << label;
                EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
                    << "TRAC0, " << label;
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
