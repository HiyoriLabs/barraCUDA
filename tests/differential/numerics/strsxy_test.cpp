// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STRSXY against the reference, in Cartesian and spherical coordinates, with
// and without obstacles (NUMOBS), stationary and nonstationary (NSTATC) with
// the old action density from AC2 (ITERMX 1) or AC1, over direction ranges
// that may wrap around the circle or be empty. The matrices start from zero
// or from earlier terms.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/strsxy.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void strsxy_(const int* isstop, const int* idcmin, const int* idcmax, const float* cax,
                        const float* cay, const float* ac2, const float* ac1, float* imatra,
                        float* imatda, const float* rdx, const float* rdy, const float* obredf,
                        float* trac0, float* trac1);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imatra, imatda, trac0, trac1;
};

TEST(Strsxy, MatchesReference) {
    model::Modules m{};
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    auto& c4 = m.swcomm4;
    c3.mdc = 36;
    c3.msc = 12;
    c3.mcgrd = 10;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    // Mostly in (0, 1], but sometimes exactly 0 or 1.
    const auto fraction = [&] {
        const float u = unit(rng);
        return u < 0.125F ? 0.F : (u < 0.25F ? 1.F : u);
    };
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const int mdc = c3.mdc;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto bins = static_cast<std::size_t>(mdc) * msc;
    std::vector<float> cax(bins * micmax), cay(bins * micmax);
    for (std::size_t i = 0; i < cax.size(); ++i) {
        cax[i] = uniform(-15.F, 15.F);
        cay[i] = uniform(-15.F, 15.F);
    }
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> ac2(bins * mcgrd), ac1(bins * mcgrd);
    for (std::size_t i = 0; i < ac2.size(); ++i) {
        ac2[i] = fraction();
        ac1[i] = fraction();
    }
    std::vector<float> obredf(bins * 2);
    for (float& f : obredf) {
        f = fraction();
    }
    std::vector<float> rdx(micmax), rdy(micmax);
    std::vector<int> idcmin(msc), idcmax(msc);

    for (const int kspher : {0, 1}) {
        c4.kspher = kspher;
        for (const int numobs : {0, 2}) {
            c3.numobs = numobs;
            for (const int nstatc : {0, 1}) {
                c3.nstatc = nstatc;
                for (const int itermx : {1, 3}) {
                    c3.itermx = itermx;
                    for (int sample = 0; sample < 4; ++sample) {
                        for (int ic = 1; ic <= 3; ++ic) {
                            c3.kcgrd(ic) = point(rng);
                        }
                        for (int ic = 1; ic <= micmax; ++ic) {
                            c3.coslat(ic) = uniform(0.2F, 1.F);
                            rdx[static_cast<std::size_t>(ic - 1)] = uniform(-0.02F, 0.02F);
                            rdy[static_cast<std::size_t>(ic - 1)] = uniform(-0.02F, 0.02F);
                        }
                        c2.rdtim = 1. / static_cast<double>(uniform(60.F, 3600.F));
                        for (std::size_t is = 0; is < msc; ++is) {
                            idcmin[is] = static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) -
                                         (mdc / 2);
                            idcmax[is] = idcmin[is] - 1 +
                                         static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                        }
                        const int isstop = static_cast<int>(rng() % (msc + 1));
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
                        strsxy(m, io, isstop, idcmin.data(), idcmax.data(), cax.data(), cay.data(),
                               ac2.data(), ac1.data(), port.imatra.data(), port.imatda.data(),
                               rdx.data(), rdy.data(), obredf.data(), port.trac0.data(),
                               port.trac1.data());
                        strsxy_(&isstop, idcmin.data(), idcmax.data(), cax.data(), cay.data(),
                                ac2.data(), ac1.data(), ref.imatra.data(), ref.imatda.data(),
                                rdx.data(), rdy.data(), obredf.data(), ref.trac0.data(),
                                ref.trac1.data());
                        const auto label = ::testing::Message()
                                           << "KSPHER " << kspher << ", NUMOBS " << numobs
                                           << ", NSTATC " << nstatc << ", ITERMX " << itermx
                                           << ", sample " << sample;
                        EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                            << "IMATRA, " << label;
                        EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                            << "IMATDA, " << label;
                        EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
                            << "TRAC0, " << label;
                        EXPECT_EQ(differential::mismatches<float>(port.trac1, ref.trac1), "")
                            << "TRAC1, " << label;
                        model::Modules after{};
                        differential::load(after);
                        EXPECT_TRUE(differential::differences(m, after).empty()) << label;
                    }
                }
            }
        }
    }
}

// Where the two operands of a sum are NaNs of opposite signs, x86 keeps the one
// in the destination register, so the port keeps the reference's NaN only
// while GCC compiles its statements as it does SWAN's (model::kRecordAdddis).
// Here the matrices hold +NaN, and the velocities at the centre and the action
// densities upwind -NaN, so that both IMATRA's and IMATDA's sums meet two.
TEST(Strsxy, KeepsTheReferencesNaNWhereTwoMeet) {
#ifdef BARRACUDA_INSTRUMENTED
    GTEST_SKIP() << "Instrumentation changes how GCC compiles the port's statements.";
#endif
    model::Modules m{};
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 12;
    c3.mcgrd = 10;
    c3.kcgrd(1) = 1;
    c3.kcgrd(2) = 2;
    c3.kcgrd(3) = 3;
    c2.rdtim = 1. / 600.;
    fortran::Io io;

    const float plus = std::bit_cast<float>(0x7FC00000U);
    const float minus = std::bit_cast<float>(0xFFC00000U);
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto bins = static_cast<std::size_t>(c3.mdc) * msc;
    std::vector<float> cax(bins * micmax, 3.F);
    std::vector<float> cay(bins * micmax, -2.F);
    std::fill_n(cax.begin(), bins, minus);
    const std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd), minus);
    const std::vector<float> ac1(ac2.size(), minus);
    const std::vector<float> obredf(bins * 2, 1.F);
    const std::vector<float> rdx(micmax, 0.01F);
    const std::vector<float> rdy(micmax, 0.02F);
    const std::vector<int> idcmin(msc, 1);
    const std::vector<int> idcmax(msc, c3.mdc);
    const int isstop = c3.msc;

    for (const int nstatc : {0, 1}) {
        c3.nstatc = nstatc;
        const auto trac_size = bins * static_cast<std::size_t>(mtrnp);
        Matrices port{std::vector<float>(bins, plus), std::vector<float>(bins, plus),
                      std::vector<float>(trac_size, plus), std::vector<float>(trac_size, plus)};
        Matrices ref = port;
        differential::store(m);
        strsxy(m, io, isstop, idcmin.data(), idcmax.data(), cax.data(), cay.data(), ac2.data(),
               ac1.data(), port.imatra.data(), port.imatda.data(), rdx.data(), rdy.data(),
               obredf.data(), port.trac0.data(), port.trac1.data());
        strsxy_(&isstop, idcmin.data(), idcmax.data(), cax.data(), cay.data(), ac2.data(),
                ac1.data(), ref.imatra.data(), ref.imatda.data(), rdx.data(), rdy.data(),
                obredf.data(), ref.trac0.data(), ref.trac1.data());
        EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
            << "IMATRA, NSTATC " << nstatc;
        EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
            << "IMATDA, NSTATC " << nstatc;
        EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
            << "TRAC0, NSTATC " << nstatc;
        EXPECT_EQ(differential::mismatches<float>(port.trac1, ref.trac1), "")
            << "TRAC1, NSTATC " << nstatc;
    }
}

}  // namespace
}  // namespace barracuda::swan
