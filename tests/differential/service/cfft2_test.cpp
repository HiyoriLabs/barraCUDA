// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CFFT2I, CFFT2F and CFFT2B against the reference: the set-up and both
// transforms of l by m elements in arrays with a first dimension ldim of l or
// more, for lengths whose factors take every pass: 2, 3, 4, 5 and the general
// one (7, 11, 13), alone and mixed, and lengths of 1; then each argument
// that XERFFT stops the program for, run in a child process.

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "service/cfft2.hpp"
#include "service/fftpack_test.hpp"
#include "support/compare.hpp"

namespace barracuda::swan {
namespace {

// Lengths with every factor and mix of factors, and ones that SWAN uses: even
// NCOZ for the scattering and odd MXD and MYD for surf breaking.
const std::vector<std::pair<int, int>> kShapes = {
    {1, 1},   {2, 2},   {1, 4},   {4, 1},   {3, 5},   {4, 4},   {5, 7},   {6, 8},
    {7, 7},   {8, 12},  {9, 10},  {11, 13}, {12, 12}, {14, 15}, {16, 16}, {20, 18},
    {21, 22}, {25, 24}, {27, 28}, {32, 30}, {35, 36}, {49, 64}, {77, 13}, {21, 33}};

TEST(Cfft2, MatchesReference) {
    std::mt19937 rng(5101);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    fortran::Io io;
    for (const auto& [l, m] : kShapes) {
        for (const int extra : {0, 1, 3}) {
            const int ldim = l + extra;
            const int lensav = test::lensav_2d(l, m);
            const int lenwrk = 2 * l * m;
            const auto where = testing::Message() << "l " << l << ", m " << m << ", ldim " << ldim;

            // WSAVE starts with the same values on both sides, so that what a
            // transform of length 1 leaves alone compares too.
            std::vector<double> wsave = test::random_doubles(rng, static_cast<std::size_t>(lensav));
            std::vector<double> wsave_ref = wsave;
            int ier = -1;
            int ier_ref = -1;
            cfft2i(io, l, m, wsave.data(), lensav, ier);
            cfft2i_(&l, &m, wsave_ref.data(), &lensav, &ier_ref);
            EXPECT_EQ(ier, ier_ref) << where;
            EXPECT_EQ(differential::mismatches<double>(wsave, wsave_ref), "") << where;

            const auto size = static_cast<std::size_t>(ldim) * static_cast<std::size_t>(m);
            std::vector<std::complex<double>> c = test::random_complex(rng, size);
            std::vector<std::complex<double>> c_ref = c;
            std::vector<double> work = test::random_doubles(rng, static_cast<std::size_t>(lenwrk));
            std::vector<double> work_ref = work;

            cfft2f(io, ldim, l, m, c.data(), wsave.data(), lensav, work.data(), lenwrk, ier);
            cfft2f_(&ldim, &l, &m, c_ref.data(), wsave_ref.data(), &lensav, work_ref.data(),
                    &lenwrk, &ier_ref);
            EXPECT_EQ(ier, ier_ref) << where << ", forward";
            EXPECT_EQ(differential::mismatches<double>(test::parts(c), test::parts(c_ref)), "")
                << where << ", forward";
            EXPECT_EQ(differential::mismatches<double>(work, work_ref), "") << where << ", forward";

            // The backward transform, of the forward one's result and of
            // random values.
            for (int input = 0; input < 2; ++input) {
                if (input == 1) {
                    c = test::random_complex(rng, size);
                    c_ref = c;
                }
                cfft2b(io, ldim, l, m, c.data(), wsave.data(), lensav, work.data(), lenwrk, ier);
                cfft2b_(&ldim, &l, &m, c_ref.data(), wsave_ref.data(), &lensav, work_ref.data(),
                        &lenwrk, &ier_ref);
                EXPECT_EQ(ier, ier_ref) << where << ", backward " << input;
                EXPECT_EQ(differential::mismatches<double>(test::parts(c), test::parts(c_ref)), "")
                    << where << ", backward " << input;
                EXPECT_EQ(differential::mismatches<double>(work, work_ref), "")
                    << where << ", backward " << input;
            }
        }
    }
}

// The arguments of a call, which may be invalid.
struct Arguments {
    std::string name;
    int ldim = 0;
    int l = 0;
    int m = 0;
    int lensav = 0;
    int lenwrk = 0;
};

// What the port and the reference write and return, or how they stop, for
// cfft2i (routine 0), cfft2f (1) or cfft2b (2) with these arguments.
void expect_same_exit(int routine, const Arguments& a) {
    // Arrays large enough for any valid call of these sizes.
    std::mt19937 rng(17);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto lensav_valid = static_cast<std::size_t>(test::lensav_2d(a.l, a.m));
    std::vector<double> wsave(lensav_valid);
    {
        fortran::Io io;
        int ier = 0;
        cfft2i(io, a.l, a.m, wsave.data(), static_cast<int>(lensav_valid), ier);
    }
    const auto ldim = static_cast<std::size_t>(std::max(a.ldim, a.l));
    std::vector<std::complex<double>> c0 =
        test::random_complex(rng, ldim * static_cast<std::size_t>(a.m));
    std::vector<double> work0 = test::random_doubles(rng, 2 * ldim * static_cast<std::size_t>(a.m));

    const differential::io::Exit reference = test::reference_child([&] {
        std::vector<double> ws = wsave;
        std::vector<std::complex<double>> c = c0;
        std::vector<double> work = work0;
        int ier = -1;
        if (routine == 0) {
            cfft2i_(&a.l, &a.m, ws.data(), &a.lensav, &ier);
        } else if (routine == 1) {
            cfft2f_(&a.ldim, &a.l, &a.m, c.data(), ws.data(), &a.lensav, work.data(), &a.lenwrk,
                    &ier);
        } else {
            cfft2b_(&a.ldim, &a.l, &a.m, c.data(), ws.data(), &a.lensav, work.data(), &a.lenwrk,
                    &ier);
        }
        (void)std::printf("ier %d\n", ier);
    });
    const differential::io::Exit port = test::port_child([&](fortran::Io& io) {
        std::vector<double> ws = wsave;
        std::vector<std::complex<double>> c = c0;
        std::vector<double> work = work0;
        int ier = -1;
        if (routine == 0) {
            cfft2i(io, a.l, a.m, ws.data(), a.lensav, ier);
        } else if (routine == 1) {
            cfft2f(io, a.ldim, a.l, a.m, c.data(), ws.data(), a.lensav, work.data(), a.lenwrk, ier);
        } else {
            cfft2b(io, a.ldim, a.l, a.m, c.data(), ws.data(), a.lensav, work.data(), a.lenwrk, ier);
        }
        (void)io.flush(6);
        (void)std::printf("ier %d\n", ier);
    });
    SCOPED_TRACE(a.name);
    EXPECT_EQ(port.status, reference.status);
    EXPECT_EQ(port.out, reference.out);
    EXPECT_EQ(port.err, reference.err);
    // Every case stops in XERFFT, which writes its message first.
    EXPECT_EQ(reference.out.rfind("\nXERFFT - Fatal error!\n", 2), 1U) << reference.out;
}

TEST(Cfft2, StopsAsReferenceOnInvalidArguments) {
    const int l = 12;
    const int m = 10;
    const int lensav = test::lensav_2d(l, m);
    const int lenwrk = 2 * l * m;
    // CFFT2I: LENSAV too small.
    expect_same_exit(0, {"cfft2i lensav", l, l, m, lensav - 1, lenwrk});
    for (const int routine : {1, 2}) {
        // LDIM < L, LENSAV and LENWRK too small.
        expect_same_exit(routine, {"ldim", l - 1, l, m, lensav, lenwrk});
        expect_same_exit(routine, {"lensav", l, l, m, lensav - 1, lenwrk});
        expect_same_exit(routine, {"lenwrk", l, l, m, lensav, lenwrk - 1});
    }
}

}  // namespace
}  // namespace barracuda::swan
