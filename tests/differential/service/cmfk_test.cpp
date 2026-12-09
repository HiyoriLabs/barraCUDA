// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The passes of FFTPACK 5.1's complex transforms, CMF2KB to CMF5KF for the
// factors 2 to 5 and CMFGKB and CMFGKF for 7, 11 and 13, and the transforms
// CMFM1B and CMFM1F that run them, against the reference. Each pass runs on
// random data and tables in each of its forms: alone in place (IDO 1 and NA
// 0), from the work array back (NA 1) and with IDO above 1, with up to three
// sequences in the layouts of CFFT2F's and CFFT2B's two calls and as one
// sequence; CMFM1B and CMFM1F transform lengths with every mix of factors.

#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "service/cfftm.hpp"
#include "service/cmfk.hpp"
#include "service/cmfm1.hpp"
#include "service/fftpack_test.hpp"
#include "support/compare.hpp"

// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" {
using RadixPass = void(const int* lot, const int* ido, const int* l1, const int* na, double* cc,
                       const int* im1, const int* in1, double* ch, const int* im2, const int* in2,
                       const double* wa);
RadixPass cmf2kb_, cmf2kf_, cmf3kb_, cmf3kf_, cmf4kb_, cmf4kf_, cmf5kb_, cmf5kf_;
using GeneralPass = void(const int* lot, const int* ido, const int* ip, const int* l1,
                         const int* lid, const int* na, double* cc, double* cc1, const int* im1,
                         const int* in1, double* ch, double* ch1, const int* im2, const int* in2,
                         const double* wa);
GeneralPass cmfgkb_, cmfgkf_;
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

namespace barracuda::swan {
namespace {

using PortPass = void(int lot, int ido, int l1, int na, double* cc_, int im1, int in1, double* ch_,
                      int im2, int in2, const double* wa_);
using PortGeneralPass = void(int lot, int ido, int ip, int l1, int lid, int na, double* cc_,
                             double* cc1_, int im1, int in1, double* ch_, double* ch1_, int im2,
                             int in2, const double* wa_);

// LOT sequences JUMP apart of N elements INC apart, as CMFM1B and CMFM1F
// pass the complex array, which is C(LENC), to the passes.
struct Layout {
    int lot;
    int jump;
    int inc;
};

// The layouts of CFFT2F's and CFFT2B's two calls, for l or m of 3 and a first
// dimension of n + 2, and one sequence.
std::vector<Layout> layouts(int n) {
    return {{3, 1, 5}, {3, n + 2, 1}, {1, 1, 1}};
}

// A pass's arrays: the complex sequences c and the work array, and a table.
struct Arrays {
    std::vector<double> c;
    std::vector<double> work;
    std::vector<double> wa;
};

Arrays arrays(std::mt19937& rng, const Layout& s, int n, int ido, int ip) {
    const int lenc = (s.lot - 1) * s.jump + s.inc * (n - 1) + 1;
    return {test::random_doubles(rng, 2 * static_cast<std::size_t>(lenc)),
            test::random_doubles(rng, 2 * static_cast<std::size_t>(s.lot * n)),
            test::random_doubles(
                rng, static_cast<std::size_t>(ido) * static_cast<std::size_t>(ip - 1) * 2)};
}

// Calls a pass as CMFM1B and CMFM1F do: from c to the work array (NA 0) or
// back (NA 1).
template <typename Call>
void call_pass(const Call& call, Arrays& a, const Layout& s, int na) {
    const int one = 1;
    if (na == 0) {
        call(a.c.data(), &s.jump, &s.inc, a.work.data(), &one, &s.lot);
    } else {
        call(a.work.data(), &one, &s.lot, a.c.data(), &s.jump, &s.inc);
    }
}

void expect_same(const Arrays& port, const Arrays& reference, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<double>(port.c, reference.c), "") << where;
    EXPECT_EQ(differential::mismatches<double>(port.work, reference.work), "") << where;
}

struct Radix {
    const char* name;
    int ip;
    PortPass* port;
    RadixPass* reference;
};

TEST(Cmfk, RadixPassesMatchReference) {
    std::mt19937 rng(5105);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<Radix> passes = {
        {"cmf2kb", 2, cmf2kb, cmf2kb_}, {"cmf2kf", 2, cmf2kf, cmf2kf_},
        {"cmf3kb", 3, cmf3kb, cmf3kb_}, {"cmf3kf", 3, cmf3kf, cmf3kf_},
        {"cmf4kb", 4, cmf4kb, cmf4kb_}, {"cmf4kf", 4, cmf4kf, cmf4kf_},
        {"cmf5kb", 5, cmf5kb, cmf5kb_}, {"cmf5kf", 5, cmf5kf, cmf5kf_}};
    for (const Radix& pass : passes) {
        for (const int ido : {1, 2, 3, 5}) {
            for (const int l1 : {1, 2, 3}) {
                const int n = l1 * pass.ip * ido;
                for (const int na : {0, 1}) {
                    for (const Layout& s : layouts(n)) {
                        Arrays port = arrays(rng, s, n, ido, pass.ip);
                        Arrays reference = port;
                        call_pass(
                            [&](double* cc, const int* im1, const int* in1, double* ch,
                                const int* im2, const int* in2) {
                                pass.port(s.lot, ido, l1, na, cc, *im1, *in1, ch, *im2, *in2,
                                          port.wa.data());
                            },
                            port, s, na);
                        call_pass(
                            [&](double* cc, const int* im1, const int* in1, double* ch,
                                const int* im2, const int* in2) {
                                pass.reference(&s.lot, &ido, &l1, &na, cc, im1, in1, ch, im2, in2,
                                               reference.wa.data());
                            },
                            reference, s, na);
                        expect_same(port, reference,
                                    testing::Message() << pass.name << ", ido " << ido << ", l1 "
                                                       << l1 << ", na " << na << ", lot " << s.lot
                                                       << ", jump " << s.jump << ", inc " << s.inc);
                    }
                }
            }
        }
    }
}

TEST(Cmfk, GeneralPassesMatchReference) {
    std::mt19937 rng(5106);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    struct General {
        const char* name;
        PortGeneralPass* port;
        GeneralPass* reference;
    };
    const std::vector<General> passes = {{"cmfgkb", cmfgkb, cmfgkb_}, {"cmfgkf", cmfgkf, cmfgkf_}};
    for (const General& pass : passes) {
        for (const int ip : {7, 11, 13}) {
            for (const int ido : {1, 2, 3}) {
                for (const int l1 : {1, 2}) {
                    const int n = l1 * ip * ido;
                    const int lid = l1 * ido;
                    for (const int na : {0, 1}) {
                        for (const Layout& s : layouts(n)) {
                            Arrays port = arrays(rng, s, n, ido, ip);
                            Arrays reference = port;
                            // Each array goes in twice, as CMFM1B and CMFM1F
                            // pass it.
                            call_pass(
                                [&](double* cc, const int* im1, const int* in1, double* ch,
                                    const int* im2, const int* in2) {
                                    pass.port(s.lot, ido, ip, l1, lid, na, cc, cc, *im1, *in1, ch,
                                              ch, *im2, *in2, port.wa.data());
                                },
                                port, s, na);
                            call_pass(
                                [&](double* cc, const int* im1, const int* in1, double* ch,
                                    const int* im2, const int* in2) {
                                    pass.reference(&s.lot, &ido, &ip, &l1, &lid, &na, cc, cc, im1,
                                                   in1, ch, ch, im2, in2, reference.wa.data());
                                },
                                reference, s, na);
                            expect_same(port, reference,
                                        testing::Message()
                                            << pass.name << ", ip " << ip << ", ido " << ido
                                            << ", l1 " << l1 << ", na " << na << ", lot " << s.lot
                                            << ", jump " << s.jump << ", inc " << s.inc);
                        }
                    }
                }
            }
        }
    }
}

TEST(Cmfm1, MatchesReference) {
    std::mt19937 rng(5107);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    fortran::Io io;
    for (const int n : {2, 3, 4, 5, 6, 7, 8, 9, 12, 14, 16, 20, 30, 35, 49, 60, 70, 77, 143}) {
        const int lensav = test::lensav_1d(n);
        std::vector<double> wsave(static_cast<std::size_t>(lensav));
        int ier = -1;
        cfftmi(io, n, wsave.data(), lensav, ier);
        ASSERT_EQ(ier, 0);
        const double* wa = wsave.data();
        const double& fnf = wsave[2 * static_cast<std::size_t>(n)];
        const double* fac = &wsave[2 * static_cast<std::size_t>(n) + 1];
        for (const Layout& s : layouts(n)) {
            for (const bool forward : {true, false}) {
                const int lenc = (s.lot - 1) * s.jump + s.inc * (n - 1) + 1;
                std::vector<std::complex<double>> c =
                    test::random_complex(rng, static_cast<std::size_t>(lenc));
                std::vector<std::complex<double>> c_ref = c;
                std::vector<double> ch =
                    test::random_doubles(rng, 2 * static_cast<std::size_t>(s.lot * n));
                std::vector<double> ch_ref = ch;
                if (forward) {
                    cmfm1f(s.lot, s.jump, n, s.inc, c.data(), ch.data(), wa, fnf, fac);
                    cmfm1f_(&s.lot, &s.jump, &n, &s.inc, c_ref.data(), ch_ref.data(), wa, &fnf,
                            fac);
                } else {
                    cmfm1b(s.lot, s.jump, n, s.inc, c.data(), ch.data(), wa, fnf, fac);
                    cmfm1b_(&s.lot, &s.jump, &n, &s.inc, c_ref.data(), ch_ref.data(), wa, &fnf,
                            fac);
                }
                const auto where = testing::Message()
                                   << "n " << n << ", lot " << s.lot << ", jump " << s.jump
                                   << ", inc " << s.inc << (forward ? ", forward" : ", backward");
                EXPECT_EQ(differential::mismatches<double>(test::parts(c), test::parts(c_ref)), "")
                    << where;
                EXPECT_EQ(differential::mismatches<double>(ch, ch_ref), "") << where;
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
