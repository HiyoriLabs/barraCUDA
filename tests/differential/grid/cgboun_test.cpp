// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CGBOUN against the reference: the end points of 1-D grids, and the
// outlines of 2-D masks with islands and holes, in a serial run (NGRBGL 0)
// and in a subdomain of a parallel one. Points that CGBOUN would remove are
// dried beforehand there. RemovesPoints leaves them, and compares the
// message for each point removed, and for a 1-D grid without a wet point.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "grid/cgboun.hpp"
#include "grid/random_grids.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void cgboun_(int* kgrpnt, int* kgrbnd);

namespace barracuda::swan {
namespace {

// The port's units are print's, if given, where both sides print; then it
// returns what the port printed.
std::string compare(int mxc, int myc, bool oned, int ngrbgl, int mcgrd,
                    const std::vector<int>& kgrpnt, differential::PrintUnit* print = nullptr) {
    constexpr int kPrintUnit = 51;
    model::Modules m{};
    if (print != nullptr) {
        m.ocpcomm4.printf = kPrintUnit;
        m.ocpcomm4.prtest = kPrintUnit;
        // Up to severe errors, the messages go to PRINT alone.
        m.ocpcomm4.maxerr = 3;
    }
    m.swcomm3.mxc = mxc;
    m.swcomm3.myc = myc;
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.oned = oned;
    m.swcomm3.ngrbnd = -3;
    m.m_parall.ngrbgl = ngrbgl;
    differential::store(m);
    fortran::Io local;
    fortran::Io& io = print != nullptr ? print->io() : local;

    const std::size_t size =
        (4 * static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc)) + 8;
    std::vector<int> kgrpnt_port = kgrpnt;
    std::vector<int> kgrpnt_ref = kgrpnt;
    std::vector<int> kgrbnd_port(size, -99);
    std::vector<int> kgrbnd_ref(size, -99);
    cgboun(m, io, kgrpnt_port.data(), kgrbnd_port.data());
    cgboun_(kgrpnt_ref.data(), kgrbnd_ref.data());
    EXPECT_EQ(differential::mismatches<int>(kgrbnd_port, kgrbnd_ref), "")
        << "mxc " << mxc << " myc " << myc << " ngrbgl " << ngrbgl;
    EXPECT_EQ(differential::mismatches<int>(kgrpnt_port, kgrpnt_ref), "");

    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
    if (print == nullptr) {
        return "";
    }
    const auto [port_text, reference_text] = print->appended();
    EXPECT_EQ(port_text, reference_text) << "mxc " << mxc << " myc " << myc;
    return port_text;
}

TEST(Cgboun, OneDimensional) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int mxc = 1; mxc <= 9; ++mxc) {
        for (const double wet : {0.3, 0.7, 1.0}) {
            std::vector<int> kgrpnt = differential::random_kgrpnt(rng, mxc, 1, wet);
            if (kgrpnt[static_cast<std::size_t>(mxc / 2)] <= 1) {
                kgrpnt[static_cast<std::size_t>(mxc / 2)] = mxc + 2;
            }
            compare(mxc, 1, true, 0, mxc + 2, kgrpnt);
        }
    }
}

TEST(Cgboun, IslandsAndHoles) {
    // Two islands split by a dry column at ix 8, the larger one with a 2 by
    // 2 hole and a notch in its lower edge.
    constexpr int mxc = 10;
    constexpr int myc = 8;
    std::vector<int> kgrpnt;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const bool hole = ix >= 4 && ix <= 5 && iy >= 4 && iy <= 5;
            const bool notch = ix == 3 && iy == 1;
            kgrpnt.push_back(hole || notch || ix == 8 ? 1 : 2);
        }
    }
    const int mcgrd = differential::stabilise(kgrpnt, mxc, myc);
    for (const int ngrbgl : {0, 40}) {
        compare(mxc, myc, false, ngrbgl, mcgrd, kgrpnt);
    }
}

TEST(Cgboun, RandomMasks) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int mxc = 2; mxc <= 9; ++mxc) {
        for (int myc = 2; myc <= 8; ++myc) {
            for (const double wet : {0.6, 0.8, 0.9, 1.0}) {
                std::vector<int> kgrpnt = differential::random_kgrpnt(rng, mxc, myc, wet);
                const int mcgrd = differential::stabilise(kgrpnt, mxc, myc);
                for (const int ngrbgl : {0, 40}) {
                    compare(mxc, myc, false, ngrbgl, mcgrd, kgrpnt);
                }
            }
        }
    }
}

// Masks as drawn, whose points in one-dimensional configurations or
// connections CGBOUN removes from the grid, with a message for each, before
// it numbers the rest again; and 1-D grids without a wet point.
TEST(Cgboun, RemovesPoints) {
    differential::PrintUnit print(51, "cgboun_test", "removes_points");
    std::mt19937 rng(5023);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    int removing = 0;
    for (int mxc = 3; mxc <= 8; ++mxc) {
        for (int myc = 3; myc <= 7; ++myc) {
            for (const double wet : {0.6, 0.75, 0.9}) {
                const std::vector<int> kgrpnt = differential::random_kgrpnt(rng, mxc, myc, wet);
                int mcgrd = 1;
                for (const int k : kgrpnt) {
                    mcgrd = k > mcgrd ? k : mcgrd;
                }
                const std::string printed = compare(mxc, myc, false, 0, mcgrd, kgrpnt, &print);
                removing += printed.find("was removed") != std::string::npos ? 1 : 0;
            }
        }
    }
    EXPECT_GT(removing, 20);
    for (const int mxc : {1, 4}) {
        const std::string printed =
            compare(mxc, 1, true, 0, 1, std::vector<int>(static_cast<std::size_t>(mxc), 1), &print);
        EXPECT_NE(printed.find("No valid gridpoint"), std::string::npos) << mxc;
    }
}

}  // namespace
}  // namespace barracuda::swan
