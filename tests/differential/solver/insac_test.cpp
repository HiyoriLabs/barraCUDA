// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// INSAC against the reference: every combination of subdomain edges, two
// row ranges, dry and excluded points, and spectra that are ordinary, empty,
// negative, denormal, infinite or NaN.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/insac.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void insac_(const float* ac2, const float* spcsig, const float* dep2, float* hsacc2,
                       float* sacc2, const int* kgrpnt, const int* i1myc, const int* i2myc);

namespace barracuda::swan {
namespace {

constexpr int mdc = 6;
constexpr int msc = 5;
constexpr int mxc = 9;
constexpr int myc = 8;
constexpr int mcgrd = (mxc * myc) + 1;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};
constexpr float depmin = 0.05F;

// One point's spectrum: ordinary, or one of the edge cases by kind.
void spectrum(std::mt19937& rng, int kind, float* ac2) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-4.F, 1.F);
    for (std::size_t i = 0; i < nbins; ++i) {
        const float a = unit(rng) * std::pow(10.F, decade(rng));
        switch (kind) {
            case 1:
                ac2[i] = 0.F;
                break;
            case 2:
                ac2[i] = i % 3 == 0 ? a : -a;
                break;
            case 3:
                ac2[i] = 1.E-44F;
                break;
            default:
                ac2[i] = a;
                break;
        }
    }
    if (kind == 4) {
        ac2[7] = std::numeric_limits<float>::infinity();
    } else if (kind == 5) {
        ac2[11] = std::numeric_limits<float>::quiet_NaN();
    }
}

TEST(Insac, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> kinds(0, 9);

    std::vector<float> spcsig(msc);
    for (std::size_t is = 0; is < msc; ++is) {
        spcsig[is] = 0.3F * std::pow(1.21F, static_cast<float>(is)) * (1.F + (0.01F * unit(rng)));
    }

    for (int edges = 0; edges < 16; ++edges) {
        for (const auto& [i1myc, i2myc] : {std::pair{1, myc}, std::pair{2, myc - 2}}) {
            model::Modules m{};
            m.swcomm3.mdc = mdc;
            m.swcomm3.msc = msc;
            m.swcomm3.mcgrd = mcgrd;
            m.swcomm3.mxc = mxc;
            m.swcomm3.myc = myc;
            m.swcomm3.depmin = depmin;
            m.swcomm3.frintf = 0.1906204F;
            m.swcomm3.ddir = 0.1745329F;
            m.m_parall.lmxf = (edges & 1) != 0;
            m.m_parall.lmxl = (edges & 2) != 0;
            m.m_parall.lmyf = (edges & 4) != 0;
            m.m_parall.lmyl = (edges & 8) != 0;
            differential::store(m);
            fortran::Io io;

            // Point 1 stands for the excluded points, as in SWAN.
            std::vector<int> kgrpnt(std::size_t{mxc} * std::size_t{myc});
            for (std::size_t i = 0; i < kgrpnt.size(); ++i) {
                kgrpnt[i] = unit(rng) < 0.1F ? 1 : static_cast<int>(i) + 2;
            }
            std::vector<float> dep2(mcgrd);
            std::vector<float> ac2(nbins * std::size_t{mcgrd});
            for (std::size_t i = 0; i < dep2.size(); ++i) {
                const float u = unit(rng);
                dep2[i] = u < 0.1F ? depmin : (u < 0.2F ? -1.F : 10.F * u);
                spectrum(rng, kinds(rng), &ac2[i * nbins]);
            }
            std::vector<float> hsacc2(mcgrd, -9.F);
            std::vector<float> sacc2(mcgrd, -9.F);
            std::vector<float> hsacc2_ref = hsacc2;
            std::vector<float> sacc2_ref = sacc2;

            insac(m, io, ac2.data(), spcsig.data(), dep2.data(), hsacc2.data(), sacc2.data(),
                  kgrpnt.data(), i1myc, i2myc);
            insac_(ac2.data(), spcsig.data(), dep2.data(), hsacc2_ref.data(), sacc2_ref.data(),
                   kgrpnt.data(), &i1myc, &i2myc);

            const std::string name = "edges " + std::to_string(edges) + " rows " +
                                     std::to_string(i1myc) + ".." + std::to_string(i2myc);
            EXPECT_EQ(differential::mismatches<float>(hsacc2, hsacc2_ref), "") << name;
            EXPECT_EQ(differential::mismatches<float>(sacc2, sacc2_ref), "") << name;

            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty()) << name;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
