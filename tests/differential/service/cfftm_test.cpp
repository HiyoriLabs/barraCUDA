// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// CFFTMI, CFFTMF, CFFTMB and XERCON against the reference: the set-up and
// both transforms of several sequences of lengths whose factors take every
// pass (2, 3, 4, 5 and the general one, 7, 11 and 13), with the layouts of
// CFFT2F and CFFT2B and others; the consistency check for random
// increments; then each argument that XERFFT stops the program for, run in
// a child process.

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "service/cfftm.hpp"
#include "service/fftpack_test.hpp"
#include "support/compare.hpp"

namespace barracuda::swan {
namespace {

const std::vector<int> kLengths = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,  14,
                                   15, 16, 20, 21, 25, 27, 28, 30, 35, 49, 64, 77, 121, 143};

// LOT sequences JUMP apart of N elements INC apart.
struct Layout {
    int lot;
    int jump;
    int inc;
};

// The layouts of CFFT2F's and CFFT2B's two calls, for l or m of 3 and a first
// dimension of 5, one sequence, and sequences one after another or
// interleaved.
std::vector<Layout> layouts(int n) {
    return {{3, 1, 5}, {3, 5 * n, 1}, {1, 1, 1}, {4, n, 1}, {2, 1, 2}};
}

TEST(Cfftmi, MatchesReference) {
    std::mt19937 rng(5102);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    fortran::Io io;
    for (const int n : kLengths) {
        const int lensav = test::lensav_1d(n);
        std::vector<double> wsave = test::random_doubles(rng, static_cast<std::size_t>(lensav));
        std::vector<double> wsave_ref = wsave;
        int ier = -1;
        int ier_ref = -1;
        cfftmi(io, n, wsave.data(), lensav, ier);
        cfftmi_(&n, wsave_ref.data(), &lensav, &ier_ref);
        EXPECT_EQ(ier, ier_ref) << "n " << n;
        EXPECT_EQ(differential::mismatches<double>(wsave, wsave_ref), "") << "n " << n;
    }
}

TEST(Cfftm, MatchesReference) {
    std::mt19937 rng(5103);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    fortran::Io io;
    for (const int n : kLengths) {
        const int lensav = test::lensav_1d(n);
        std::vector<double> wsave(static_cast<std::size_t>(lensav));
        int ier = -1;
        cfftmi(io, n, wsave.data(), lensav, ier);
        ASSERT_EQ(ier, 0);
        for (const Layout& s : layouts(n)) {
            const int lenc = (s.lot - 1) * s.jump + s.inc * (n - 1) + 1;
            const int lenwrk = 2 * s.lot * n;
            for (const bool forward : {true, false}) {
                const auto where = testing::Message()
                                   << "n " << n << ", lot " << s.lot << ", jump " << s.jump
                                   << ", inc " << s.inc << (forward ? ", forward" : ", backward");
                std::vector<std::complex<double>> c =
                    test::random_complex(rng, static_cast<std::size_t>(lenc));
                std::vector<std::complex<double>> c_ref = c;
                std::vector<double> work =
                    test::random_doubles(rng, static_cast<std::size_t>(lenwrk));
                std::vector<double> work_ref = work;
                int ier_ref = -1;
                if (forward) {
                    cfftmf(io, s.lot, s.jump, n, s.inc, c.data(), lenc, wsave.data(), lensav,
                           work.data(), lenwrk, ier);
                    cfftmf_(&s.lot, &s.jump, &n, &s.inc, c_ref.data(), &lenc, wsave.data(), &lensav,
                            work_ref.data(), &lenwrk, &ier_ref);
                } else {
                    cfftmb(io, s.lot, s.jump, n, s.inc, c.data(), lenc, wsave.data(), lensav,
                           work.data(), lenwrk, ier);
                    cfftmb_(&s.lot, &s.jump, &n, &s.inc, c_ref.data(), &lenc, wsave.data(), &lensav,
                            work_ref.data(), &lenwrk, &ier_ref);
                }
                EXPECT_EQ(ier, ier_ref) << where;
                EXPECT_EQ(differential::mismatches<double>(test::parts(c), test::parts(c_ref)), "")
                    << where;
                EXPECT_EQ(differential::mismatches<double>(work, work_ref), "") << where;
            }
        }
    }
}

TEST(Xercon, MatchesReference) {
    std::mt19937 rng(5104);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> value(1, 12);
    int consistent = 0;
    int inconsistent = 0;
    for (int sample = 0; sample < 2000; ++sample) {
        const int inc = value(rng);
        const int jump = value(rng);
        const int n = value(rng);
        const int lot = value(rng);
        const bool port = xercon(inc, jump, n, lot);
        const int reference = xercon_(&inc, &jump, &n, &lot);
        EXPECT_EQ(port ? 1 : 0, reference)
            << "inc " << inc << ", jump " << jump << ", n " << n << ", lot " << lot;
        ++(port ? consistent : inconsistent);
    }
    EXPECT_GT(consistent, 100);
    EXPECT_GT(inconsistent, 100);
}

// The arguments of a call of CFFTMI (routine 0), CFFTMF (1) or CFFTMB (2),
// which may be invalid.
struct Arguments {
    std::string name;
    int lot = 0;
    int jump = 0;
    int n = 0;
    int inc = 0;
    int lenc = 0;
    int lensav = 0;
    int lenwrk = 0;
};

void expect_same_exit(int routine, const Arguments& a) {
    std::mt19937 rng(18);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto lensav_valid = static_cast<std::size_t>(test::lensav_1d(a.n));
    std::vector<double> wsave(lensav_valid);
    {
        fortran::Io io;
        int ier = 0;
        cfftmi(io, a.n, wsave.data(), static_cast<int>(lensav_valid), ier);
    }
    // Arrays large enough for the sizes the arguments claim and for a valid
    // call.
    const auto lenc =
        static_cast<std::size_t>(std::max(a.lenc, (a.lot - 1) * a.jump + a.inc * (a.n - 1) + 1));
    const std::vector<std::complex<double>> c0 = test::random_complex(rng, lenc);
    const std::vector<double> work0 =
        test::random_doubles(rng, static_cast<std::size_t>(std::max(a.lenwrk, 2 * a.lot * a.n)));

    const differential::io::Exit reference = test::reference_child([&] {
        std::vector<double> ws = wsave;
        std::vector<std::complex<double>> c = c0;
        std::vector<double> work = work0;
        int ier = -1;
        if (routine == 0) {
            cfftmi_(&a.n, ws.data(), &a.lensav, &ier);
        } else if (routine == 1) {
            cfftmf_(&a.lot, &a.jump, &a.n, &a.inc, c.data(), &a.lenc, ws.data(), &a.lensav,
                    work.data(), &a.lenwrk, &ier);
        } else {
            cfftmb_(&a.lot, &a.jump, &a.n, &a.inc, c.data(), &a.lenc, ws.data(), &a.lensav,
                    work.data(), &a.lenwrk, &ier);
        }
        (void)std::printf("ier %d\n", ier);
    });
    const differential::io::Exit port = test::port_child([&](fortran::Io& io) {
        std::vector<double> ws = wsave;
        std::vector<std::complex<double>> c = c0;
        std::vector<double> work = work0;
        int ier = -1;
        if (routine == 0) {
            cfftmi(io, a.n, ws.data(), a.lensav, ier);
        } else if (routine == 1) {
            cfftmf(io, a.lot, a.jump, a.n, a.inc, c.data(), a.lenc, ws.data(), a.lensav,
                   work.data(), a.lenwrk, ier);
        } else {
            cfftmb(io, a.lot, a.jump, a.n, a.inc, c.data(), a.lenc, ws.data(), a.lensav,
                   work.data(), a.lenwrk, ier);
        }
        (void)io.flush(6);
        (void)std::printf("ier %d\n", ier);
    });
    SCOPED_TRACE(a.name);
    EXPECT_EQ(port.status, reference.status);
    EXPECT_EQ(port.out, reference.out);
    EXPECT_EQ(port.err, reference.err);
    EXPECT_EQ(reference.out.rfind("\nXERFFT - Fatal error!\n", 2), 1U) << reference.out;
}

TEST(Cfftm, StopsAsReferenceOnInvalidArguments) {
    const int n = 12;
    const int lot = 3;
    const int lensav = test::lensav_1d(n);
    // CFFTMI: LENSAV too small.
    expect_same_exit(0, {"cfftmi lensav", lot, 1, n, lot, 0, lensav - 1, 0});
    for (const int routine : {1, 2}) {
        const int lenc = (lot - 1) * 1 + lot * (n - 1) + 1;
        const int lenwrk = 2 * lot * n;
        // LENC, LENSAV and LENWRK too small, and sequences that overlap.
        expect_same_exit(routine, {"lenc", lot, 1, n, lot, lenc - 1, lensav, lenwrk});
        expect_same_exit(routine, {"lensav", lot, 1, n, lot, lenc, lensav - 1, lenwrk});
        expect_same_exit(routine, {"lenwrk", lot, 1, n, lot, lenc, lensav, lenwrk - 1});
        expect_same_exit(routine, {"inconsistent", lot, 1, n, 1, lenc, lensav, lenwrk});
    }
}

}  // namespace
}  // namespace barracuda::swan
