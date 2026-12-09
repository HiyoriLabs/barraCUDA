// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// R8_FACTOR, R8_TABLES and R8_MCFTI1 against the reference: the factors of
// every length up to 300, the tables of passes of factor 2 to 13 on
// sequences of 1 to 20, and the whole set-up of lengths up to 200, written
// into arrays of random values so that what they leave alone compares too.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <vector>

#include "service/fftpack_test.hpp"
#include "service/r8_mcfti1.hpp"
#include "support/compare.hpp"

namespace barracuda::swan {
namespace {

TEST(R8Factor, MatchesReference) {
    std::mt19937 rng(5108);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int n = 0; n <= 300; ++n) {
        std::vector<double> fac = test::random_doubles(rng, 16);
        std::vector<double> fac_ref = fac;
        int nf = -1;
        int nf_ref = -1;
        r8_factor(n, nf, fac.data());
        r8_factor_(&n, &nf_ref, fac_ref.data());
        EXPECT_EQ(nf, nf_ref) << "n " << n;
        EXPECT_EQ(differential::mismatches<double>(fac, fac_ref), "") << "n " << n;
    }
}

TEST(R8Tables, MatchesReference) {
    std::mt19937 rng(5109);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int ip = 2; ip <= 13; ++ip) {
        for (int ido = 1; ido <= 20; ++ido) {
            const auto size = static_cast<std::size_t>(ido) * static_cast<std::size_t>(ip - 1) * 2;
            std::vector<double> wa = test::random_doubles(rng, size);
            std::vector<double> wa_ref = wa;
            r8_tables(ido, ip, wa.data());
            r8_tables_(&ido, &ip, wa_ref.data());
            EXPECT_EQ(differential::mismatches<double>(wa, wa_ref), "")
                << "ip " << ip << ", ido " << ido;
        }
    }
}

TEST(R8Mcfti1, MatchesReference) {
    std::mt19937 rng(5110);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (int n = 1; n <= 200; ++n) {
        // CFFTMI's WSAVE: the tables, then FNF, then the factors.
        const auto lensav = static_cast<std::size_t>(test::lensav_1d(n));
        const auto iw1 = 2 * static_cast<std::size_t>(n);
        std::vector<double> wsave = test::random_doubles(rng, lensav);
        std::vector<double> wsave_ref = wsave;
        r8_mcfti1(n, wsave.data(), wsave[iw1], &wsave[iw1 + 1]);
        r8_mcfti1_(&n, wsave_ref.data(), &wsave_ref[iw1], &wsave_ref[iw1 + 1]);
        EXPECT_EQ(differential::mismatches<double>(wsave, wsave_ref), "") << "n " << n;
    }
}

}  // namespace
}  // namespace barracuda::swan
