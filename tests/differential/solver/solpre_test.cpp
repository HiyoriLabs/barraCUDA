// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLPRE against the reference: under-relaxation on and off in stationary
// and nonstationary runs, every combination of currents and full circle,
// inactive bins, and sweep sectors that are whole, partial, wrapped, single,
// empty or longer than the circle.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/solpre.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void solpre_(const float* ac2, float* ac2old, float* imatra, float* imatla,
                        float* imatda, float* imatua, float* imat5l, float* imat6u,
                        const int* idcmin, const int* idcmax, const int* anybin, const int* idtot,
                        const int* istot, const int* iddlow, const int* iddtop, const int* isstop,
                        const float* spcsig);

namespace barracuda::swan {
namespace {

constexpr int mdc = 12;
constexpr int msc = 7;
constexpr int mcgrd = 3;
constexpr int kcgrd = 3;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};

// The seven matrices SOLPRE reads or writes, port and reference alike.
struct Matrices {
    std::vector<float> ac2old = std::vector<float>(nbins);
    std::vector<float> imatra = std::vector<float>(nbins);
    std::vector<float> imatla = std::vector<float>(nbins);
    std::vector<float> imatda = std::vector<float>(nbins);
    std::vector<float> imatua = std::vector<float>(nbins);
    std::vector<float> imat5l = std::vector<float>(nbins);
    std::vector<float> imat6u = std::vector<float>(nbins);
};

TEST(Solpre, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-4.F, 1.F);
    const std::vector<std::pair<int, int>> sectors = {
        {1, 12}, {3, 8}, {-2, 4}, {9, 15}, {5, 5}, {6, 5}, {0, 13},
    };

    std::vector<float> spcsig(msc);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.3F * std::pow(1.21F, static_cast<float>(is)) * (1.F + (0.01F * unit(rng)));
    }
    const int idtot = 5;
    const int istot = 4;
    const int iddlow = -1;
    const int iddtop = 9;

    int trial = 0;
    for (const float alfa : {0.F, 0.0123457F, -0.01F}) {
        for (const int nstatc : {0, 1}) {
            for (const int icur : {0, 1}) {
                for (const bool fulcir : {true, false}) {
                    for (const int isstop : {msc, 4}) {
                        model::Modules m{};
                        m.swcomm3.mdc = mdc;
                        m.swcomm3.msc = msc;
                        m.swcomm3.mcgrd = mcgrd;
                        m.swcomm3.kcgrd(1) = kcgrd;
                        m.swcomm3.pnums(30) = alfa;
                        m.swcomm3.nstatc = nstatc;
                        m.swcomm3.icur = icur;
                        m.swcomm3.fulcir = fulcir;
                        differential::store(m);
                        fortran::Io io;

                        std::vector<float> ac2(nbins * std::size_t{mcgrd});
                        for (float& a : ac2) {
                            a = unit(rng) * std::pow(10.F, decade(rng));
                        }
                        Matrices port;
                        for (std::vector<float>* matrix :
                             {&port.ac2old, &port.imatra, &port.imatla, &port.imatda, &port.imatua,
                              &port.imat5l, &port.imat6u}) {
                            for (float& a : *matrix) {
                                a = (unit(rng) - 0.3F) * std::pow(10.F, decade(rng));
                            }
                        }
                        Matrices ref = port;
                        const auto anybin = std::make_unique<bool[]>(nbins);
                        std::vector<int> anybin_ref(nbins);
                        for (std::size_t i = 0; i < nbins; ++i) {
                            anybin[i] = unit(rng) < 0.7F;
                            anybin_ref[i] = anybin[i] ? 1 : 0;
                        }
                        std::vector<int> idcmin(msc);
                        std::vector<int> idcmax(msc);
                        for (std::size_t is = 0; is < msc; ++is) {
                            const auto& [lo, hi] =
                                sectors[(is + static_cast<std::size_t>(trial)) % sectors.size()];
                            idcmin[is] = lo;
                            idcmax[is] = hi;
                        }

                        solpre(m, io, ac2.data(), port.ac2old.data(), port.imatra.data(),
                               port.imatla.data(), port.imatda.data(), port.imatua.data(),
                               port.imat5l.data(), port.imat6u.data(), idcmin.data(), idcmax.data(),
                               anybin.get(), idtot, istot, iddlow, iddtop, isstop, spcsig.data());
                        solpre_(ac2.data(), ref.ac2old.data(), ref.imatra.data(), ref.imatla.data(),
                                ref.imatda.data(), ref.imatua.data(), ref.imat5l.data(),
                                ref.imat6u.data(), idcmin.data(), idcmax.data(), anybin_ref.data(),
                                &idtot, &istot, &iddlow, &iddtop, &isstop, spcsig.data());

                        const std::string name = "alfa " + std::to_string(alfa) + " nstatc " +
                                                 std::to_string(nstatc) + " icur " +
                                                 std::to_string(icur) + " fulcir " +
                                                 std::to_string(static_cast<int>(fulcir)) +
                                                 " isstop " + std::to_string(isstop);
                        EXPECT_EQ(differential::mismatches<float>(port.ac2old, ref.ac2old), "")
                            << name;
                        EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                            << name;
                        EXPECT_EQ(differential::mismatches<float>(port.imatla, ref.imatla), "")
                            << name;
                        EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                            << name;
                        EXPECT_EQ(differential::mismatches<float>(port.imatua, ref.imatua), "")
                            << name;
                        EXPECT_EQ(differential::mismatches<float>(port.imat5l, ref.imat5l), "")
                            << name;
                        EXPECT_EQ(differential::mismatches<float>(port.imat6u, ref.imat6u), "")
                            << name;

                        model::Modules after{};
                        differential::load(after);
                        EXPECT_TRUE(differential::differences(m, after).empty()) << name;
                        ++trial;
                    }
                }
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
