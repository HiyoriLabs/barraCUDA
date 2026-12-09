// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SSHAPE against the reference: every frequency shape (Pierson-Moskowitz,
// JONSWAP, one bin, Gaussian and TMA), with the peak or the mean period,
// directional spreading in degrees or as a power, on either side of the
// power of 12 below which GAMMAF normalises it, over a full circle and a
// sector, with nautical and Cartesian directions on either side of the
// [0, 360) interval DEGCNV folds them into. Messages compares the messages
// and the test output.

#include <gtest/gtest.h>

#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/ssfill.hpp"
#include "grid/sshape.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void sshape_(float* acloc, const float* spcsig, const float* spcdir, const int* fshapl,
                        const int* dshapl);

namespace barracuda::swan {
namespace {

constexpr int kPrintUnit = 52;

struct Spreading {
    int dshapl;
    float value;
};

struct Sea {
    float hs;
    float period;
};

// One case: the shapes, the sea state and the spectral grid.
struct Case {
    int fshapl;
    Spreading spreading;
    float hs;
    float period;
    float direction;
    bool fulcir;
    bool bnaut;
    int itest = 0;
};

// Runs SSHAPE on both sides and compares ACLOC and the modules, and with
// print, what both print, which it returns.
std::string check(const Case& c, differential::PrintUnit* print = nullptr) {
    constexpr float pi = std::numbers::pi_v<float>;
    constexpr int msc = 32;
    model::Modules m{};
    model::Swcomm3& c3 = m.swcomm3;
    c3.pi = pi;
    c3.pi2 = 2.F * pi;
    c3.grav = 9.81F;
    c3.bnaut = c.bnaut;
    c3.dnorth = 90.F;
    c3.fulcir = c.fulcir;
    c3.msc = msc;
    c3.slow = 2.F * pi * 0.04F;
    c3.shig = 2.F * pi * 1.F;
    if (c.fulcir) {
        c3.mdc = 36;
        c3.spdir1 = 0.F;
        c3.ddir = (2.F * pi) / 36.F;
    } else {
        c3.mdc = 19;
        c3.spdir1 = 0.F;
        c3.ddir = (0.5F * pi) / 18.F;
    }
    m.swcomm2.optg = 1;
    c3.pwtail(1) = 4.F;
    c3.pshape(1) = 3.3F;
    c3.pshape(2) = 2.F * pi * 0.01F;
    c3.pshape(3) = 15.F;
    if (print != nullptr) {
        m.ocpcomm4.printf = kPrintUnit;
        m.ocpcomm4.prtest = kPrintUnit;
        // Up to severe errors, the messages go to PRINT alone.
        m.ocpcomm4.maxerr = 3;
    }

    fortran::Io local;
    fortran::Io& io = print != nullptr ? print->io() : local;
    std::vector<float> spcsig(static_cast<std::size_t>(msc));
    std::vector<float> spcdir(static_cast<std::size_t>(c3.mdc) * 6);
    ssfill(m, io, spcsig.data(), spcdir.data());
    // After SSFILL, which sets up the spectral grid for both sides.
    m.ocpcomm4.itest = c.itest;

    c3.spparm(1) = c.hs;
    c3.spparm(2) = c.period;
    if (c.fshapl == -3 && c.period == 0.F) {
        // A mean period converges only on the period of a bin.
        c3.spparm(2) = c3.pi2 / spcsig[10];
    }
    c3.spparm(3) = c.direction;
    c3.spparm(4) = c.spreading.value;
    differential::store(m);

    const std::size_t size = static_cast<std::size_t>(c3.mdc) * msc;
    std::vector<float> acloc_port(size, 9.F);
    std::vector<float> acloc_ref = acloc_port;
    sshape(m, io, acloc_port.data(), spcsig.data(), spcdir.data(), c.fshapl, c.spreading.dshapl);
    sshape_(acloc_ref.data(), spcsig.data(), spcdir.data(), &c.fshapl, &c.spreading.dshapl);
    const std::string label =
        "fshapl " + std::to_string(c.fshapl) + " dshapl " + std::to_string(c.spreading.dshapl) +
        " spreading " + std::to_string(c.spreading.value) + " hs " + std::to_string(c.hs) +
        " direction " + std::to_string(c.direction) + (c.fulcir ? " circle" : " sector");
    EXPECT_EQ(differential::mismatches<float>(acloc_port, acloc_ref), "") << label;

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << label << ": " << (differences.empty() ? "" : differences[0]);
    if (print == nullptr) {
        return "";
    }
    const auto [port_text, reference_text] = print->appended();
    EXPECT_EQ(port_text, reference_text) << label;
    return port_text;
}

TEST(Sshape, MatchesReference) {
    // Spreadings up to about 15 degrees and powers of at least 12 are
    // normalised by an approximation, wider ones and smaller powers by
    // GAMMAF. The powers of 16, 20 and 30 degrees use each of the three
    // factors SSHAPE has for them; 60 degrees gives the least power, 1. A NaN
    // spreading in degrees gives the power 1 too, as MAX(...,1.) drops it.
    const std::vector<Spreading> spreadings = {
        {1, 5.F},  {1, 15.F},  {1, 16.F}, {1, 20.F}, {1, 30.F},   {1, 60.F},
        {2, 12.F}, {2, 37.5F}, {2, 1.F},  {2, 2.5F}, {2, 11.99F}, {1, differential::kNaN}};
    const std::vector<Sea> seas = {{0.8F, 4.F}, {3.F, 11.F}};
    for (const bool fulcir : {true, false}) {
        for (const bool bnaut : {false, true}) {
            // These all put the peak direction at 30 degrees Cartesian.
            const std::vector<float> directions = bnaut ? std::vector<float>{240.F, -120.F, 600.F}
                                                        : std::vector<float>{30.F, 390.F, -330.F};
            for (const float direction : directions) {
                for (const int fshapl : {1, -1, 2, -2, 3, -3, 4, -4, 5, -5}) {
                    for (const Spreading& spreading : spreadings) {
                        for (const Sea& sea : seas) {
                            (void)check({fshapl, spreading, sea.hs, fshapl == -3 ? 0.F : sea.period,
                                         direction, fulcir, bnaut});
                        }
                    }
                }
            }
        }
    }
}

// SSHAPE's messages and test output, which both sides print: a height that
// is not positive, an unknown shape, a mean period that does not converge,
// a peak below the frequency grid, which loses height, a spreading too
// wide for the sector, a direction outside it, and the test output of
// each shape at ITEST 120.
TEST(Sshape, Messages) {
    differential::PrintUnit print(kPrintUnit, "sshape_test", "messages");
    const Spreading narrow{1, 15.F};
    const Spreading wide{1, 60.F};
    const std::vector<std::pair<Case, const char*>> cases = {
        {{2, narrow, 0.F, 8.F, 30.F, true, false}, "not positive"},
        {{6, narrow, 1.F, 8.F, 30.F, true, false}, "Wrong type"},
        {{-3, narrow, 1.F, 8.3F, 30.F, true, false, 80}, "No convergence"},
        {{1, narrow, 1.F, 40.F, 30.F, true, false, 10}, "deviation in Hs"},
        {{2, wide, 1.F, 8.F, 80.F, false, false, 10}, "integral of Cdir"},
        {{2, narrow, 1.F, 8.F, 200.F, false, false}, "outside sector"},
        {{1, narrow, 1.F, 8.F, 30.F, true, false, 120}, "SSHAPE dir"},
        {{2, narrow, 1.F, 8.F, 30.F, true, true, 120}, "SSHAPE freq."},
        {{3, wide, 1.F, 8.F, 30.F, false, false, 120}, "ID Spcdir Cdir"},
        {{4, {2, 2.5F}, 1.F, 8.F, 30.F, true, false, 120}, "SSHAPE dir"},
        {{-5, {2, 37.5F}, 1.F, 8.F, 30.F, true, false, 120}, "SSHAPE iter="},
    };
    for (const auto& [c, expected] : cases) {
        const std::string printed = check(c, &print);
        EXPECT_NE(printed.find(expected), std::string::npos) << expected << ":\n" << printed;
    }
}

}  // namespace
}  // namespace barracuda::swan
