// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLMAT against the reference: tridiagonal systems over sectors that are
// whole, partial, wrapped, single, empty or longer than the circle, with
// pivots that are tiny, zero of either sign, exactly 1E-20, infinite or NaN
// at the first, a middle or the last direction, some followed by an equally
// small sub-diagonal; frequencies with no direction in the sweep, whose back
// substitution SWAN starts in the previous frequency with 3, 4 or 6 to 9
// directions; and NaNs of both signs that meet.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "solver/solmat.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void solmat_(const int* idcmin, const int* idcmax, float* ac2, float* imatra,
                        float* imatda, const float* imatua, const float* imatla);

namespace barracuda::swan {
namespace {

constexpr int mdc = 12;
constexpr int msc = 8;
constexpr int mcgrd = 3;
constexpr int kcgrd = 2;
constexpr std::size_t nbins = std::size_t{mdc} * std::size_t{msc};

// The direction index 1..mdc of the sector's k-th entry from idcmin.
std::size_t direction(int idcmin, int k) {
    return static_cast<std::size_t>((((idcmin + k) - 1 + (2 * mdc)) % mdc) + 1);
}

TEST(Solmat, MatchesReference) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-4.F, 1.F);
    const std::vector<std::pair<int, int>> sectors = {
        {1, 12}, {3, 8}, {-2, 4}, {9, 15}, {5, 5}, {6, 5}, {0, 13}, {2, 3},
    };
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> pivots = {
        1.E-21F,
        -1.E-21F,
        0.F,
        -0.F,
        1.E-20F,
        -1.E-20F,
        1.0000001E-20F,
        -0.99999994E-20F,
        1.E-44F,
        -1.E-44F,
        inf,
        -inf,
        std::numeric_limits<float>::quiet_NaN(),
    };

    model::Modules m{};
    m.swcomm3.mdc = mdc;
    m.swcomm3.msc = msc;
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.kcgrd(1) = kcgrd;
    differential::store(m);
    fortran::Io io;

    std::size_t next_pivot = 0;
    for (int trial = 0; trial < 40; ++trial) {
        std::vector<float> ac2(nbins * std::size_t{mcgrd});
        std::vector<float> imatra(nbins);
        std::vector<float> imatda(nbins);
        std::vector<float> imatua(nbins);
        std::vector<float> imatla(nbins);
        for (float& a : ac2) {
            a = unit(rng);
        }
        for (std::size_t i = 0; i < nbins; ++i) {
            imatda[i] = 1.F + (2.F * unit(rng));
            imatla[i] = -unit(rng);
            imatua[i] = -unit(rng);
            imatra[i] = (unit(rng) - 0.2F) * std::pow(10.F, decade(rng));
        }
        std::vector<int> idcmin(msc);
        std::vector<int> idcmax(msc);
        for (std::size_t is = 0; is < msc; ++is) {
            const auto& [lo, hi] = sectors[(is + static_cast<std::size_t>(trial)) % sectors.size()];
            idcmin[is] = lo;
            idcmax[is] = hi;
            // A small pivot at the first, a middle or the last direction, or
            // none. A zero sub-diagonal keeps a later pivot as set.
            const int place = static_cast<int>((is + static_cast<std::size_t>(trial)) % 4);
            const int last = hi - lo;
            int k = -1;
            if (place == 1) {
                k = 0;
            } else if (place == 2 && last >= 2) {
                k = last / 2;
            } else if (place == 3 && last >= 0) {
                k = last;
            }
            if (k >= 0) {
                const std::size_t bin = (is * std::size_t{mdc}) + direction(lo, k) - 1;
                imatda[bin] = pivots[next_pivot % pivots.size()];
                imatla[bin] = 0.F;
                // With a sub-diagonal as small as the pivot after it, the
                // pivot's sign shows in the elimination, which a large
                // multiplier would otherwise round away.
                if (k < last && next_pivot % 2 == 1) {
                    const std::size_t after = (is * std::size_t{mdc}) + direction(lo, k + 1) - 1;
                    imatla[after] = -1.E-20F * (0.5F + unit(rng));
                }
                ++next_pivot;
            }
        }
        std::vector<float> ac2_ref = ac2;
        std::vector<float> imatra_ref = imatra;
        std::vector<float> imatda_ref = imatda;

        solmat(m, io, idcmin.data(), idcmax.data(), ac2.data(), imatra.data(), imatda.data(),
               imatua.data(), imatla.data());
        solmat_(idcmin.data(), idcmax.data(), ac2_ref.data(), imatra_ref.data(), imatda_ref.data(),
                imatua.data(), imatla.data());

        const std::string name = "trial " + std::to_string(trial);
        EXPECT_EQ(differential::mismatches<float>(ac2, ac2_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << name;
        EXPECT_EQ(differential::mismatches<float>(imatda, imatda_ref), "") << name;
    }

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

// A point's systems of ndir directions and nfreq frequencies at point 2 of 3,
// with SOLMAT's other arrays.
struct Systems {
    std::vector<float> ac2;
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> imatua;
    std::vector<float> imatla;
};

Systems systems(int ndir, int nfreq, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_real_distribution<float> decade(-4.F, 1.F);
    const auto bins = static_cast<std::size_t>(ndir) * static_cast<std::size_t>(nfreq);
    Systems s{std::vector<float>(bins * 3), std::vector<float>(bins), std::vector<float>(bins),
              std::vector<float>(bins), std::vector<float>(bins)};
    for (float& a : s.ac2) {
        a = unit(rng);
    }
    for (std::size_t i = 0; i < bins; ++i) {
        s.imatda[i] = 1.F + (2.F * unit(rng));
        s.imatla[i] = -unit(rng);
        s.imatua[i] = -unit(rng);
        s.imatra[i] = (unit(rng) - 0.2F) * std::pow(10.F, decade(rng));
    }
    return s;
}

// With 3, 4 or 6 to 9 directions, the back substitution of a frequency with no
// direction in the sweep (SWPSEL's IDCMIN 9, IDCMAX -9) starts at direction
// MOD(MDC-10,MDC)+1, 0 or less, where SWAN reads IMATDA and IMATRA and writes
// AC2 of the previous frequency. Frequencies 1 and 3 hold that direction, as
// sectors of MDC - 1 directions, wrapped where SWPSEL wraps one, that end just
// after it, so that SWAN's write replaces the solution there; frequencies 2
// and 4 are empty, and 5 the whole circle. With 5 or 10 directions an empty
// frequency starts at its own direction 1.
TEST(Solmat, BackSubstitutesAnEmptyFrequencyAsSwanDoes) {
    std::mt19937 rng(4231);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    fortran::Io io;
    constexpr int nfreq = 5;
    constexpr int point = 2;
    for (const int ndir : {3, 4, 5, 6, 7, 8, 9, 10}) {
        model::Modules m{};
        m.swcomm3.mdc = ndir;
        m.swcomm3.msc = nfreq;
        m.swcomm3.mcgrd = 3;
        m.swcomm3.kcgrd(1) = point;
        differential::store(m);

        const int start = ((ndir - 10) % ndir) + 1;
        const int aliased = start <= 0 ? start + ndir : start;
        const int last = (aliased % ndir) + 1;
        const int first = last - (ndir - 2);
        const std::vector<int> idcmin = {first, 9, first, 9, 1};
        const std::vector<int> idcmax = {last, -9, last, -9, ndir};
        const Systems in = systems(ndir, nfreq, rng);
        Systems port = in;
        Systems ref = in;
        solmat(m, io, idcmin.data(), idcmax.data(), port.ac2.data(), port.imatra.data(),
               port.imatda.data(), port.imatua.data(), port.imatla.data());
        solmat_(idcmin.data(), idcmax.data(), ref.ac2.data(), ref.imatra.data(), ref.imatda.data(),
                ref.imatua.data(), ref.imatla.data());

        const std::string name = "MDC " + std::to_string(ndir);
        EXPECT_EQ(differential::mismatches<float>(port.ac2, ref.ac2), "") << name;
        EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "") << name;
        EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "") << name;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << name;

        // Frequency 1's solution, as SWAN gives it with no other frequency,
        // differs from the overwritten one at the direction an empty
        // frequency writes.
        if (start <= 0) {
            model::Modules alone = m;
            alone.swcomm3.msc = 1;
            differential::store(alone);
            Systems one = in;
            std::vector<float> ac2(static_cast<std::size_t>(ndir) * 3);
            solmat_(idcmin.data(), idcmax.data(), ac2.data(), one.imatra.data(), one.imatda.data(),
                    one.imatua.data(), one.imatla.data());
            const auto at = static_cast<std::size_t>(aliased - 1);
            const std::size_t plane = static_cast<std::size_t>(point - 1) * nfreq * ndir;
            const std::size_t row = static_cast<std::size_t>(point - 1) * ndir;
            EXPECT_NE(std::bit_cast<std::uint32_t>(ac2[row + at]),
                      std::bit_cast<std::uint32_t>(ref.ac2[plane + at]))
                << name;
        }
    }
}

// Where the two operands of a product are NaNs of opposite signs, x86 keeps the
// one in the destination register, so the port keeps the reference's NaN only
// while GCC compiles SOLMAT's statements as it does SWAN's: solmat_alias's
// start of the back substitution must not reorder them. Here IMATLA holds NaNs
// of one sign and IMATUA of the other, which each elimination's product meets
// as a finite IMATDA subtracts it, and IMATRA a NaN at every other direction,
// which its product meets too; with MDC 8 and an empty frequency, which reads
// the previous frequency's NaNs, and MDC 12, both ways round. The divisions
// keep their numerators' NaNs here, which hides the products' own: the next
// test shows them.
TEST(Solmat, KeepsTheReferencesNaNWhereTwoMeet) {
#ifdef BARRACUDA_INSTRUMENTED
    GTEST_SKIP() << "Instrumentation changes how GCC compiles the port's statements.";
#endif
    const float plus = std::bit_cast<float>(0x7FC00000U);
    const float minus = std::bit_cast<float>(0xFFC00000U);
    fortran::Io io;
    constexpr int nfreq = 4;
    for (const int ndir : {8, 12}) {
        for (const bool swapped : {false, true}) {
            model::Modules m{};
            m.swcomm3.mdc = ndir;
            m.swcomm3.msc = nfreq;
            m.swcomm3.mcgrd = 3;
            m.swcomm3.kcgrd(1) = 2;
            differential::store(m);
            const auto bins = static_cast<std::size_t>(ndir) * static_cast<std::size_t>(nfreq);
            Systems in{std::vector<float>(bins * 3, 0.5F), std::vector<float>(bins),
                       std::vector<float>(bins, 2.F),
                       std::vector<float>(bins, swapped ? minus : plus),
                       std::vector<float>(bins, swapped ? plus : minus)};
            for (std::size_t i = 0; i < bins; ++i) {
                in.imatra[i] = i % 2 == 0 ? (swapped ? minus : plus) : 0.25F;
            }
            const std::vector<int> idcmin = {1, 9, -2, 1};
            const std::vector<int> idcmax = {ndir, -9, 3, ndir};
            Systems port = in;
            Systems ref = in;
            solmat(m, io, idcmin.data(), idcmax.data(), port.ac2.data(), port.imatra.data(),
                   port.imatda.data(), port.imatua.data(), port.imatla.data());
            solmat_(idcmin.data(), idcmax.data(), ref.ac2.data(), ref.imatra.data(),
                    ref.imatda.data(), ref.imatua.data(), ref.imatla.data());
            const std::string name =
                "MDC " + std::to_string(ndir) + (swapped ? ", signs swapped" : "");
            EXPECT_EQ(differential::mismatches<float>(port.ac2, ref.ac2), "") << name;
            EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "") << name;
            EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "") << name;
        }
    }
}

// The NaN that each product of two NaNs keeps reaches AC2 here, where IMATDA
// and IMATRA end cleared: gfortran keeps IMATUA's in the elimination's
// TEMP * IMATUA(IDM1), and AC2's in the back substitution's
// IMATUA(ID) * AC2(IDP1). Frequency 1's first pivot, IMATDA(1), is a NaN of
// one sign, which makes TEMP one, and its IMATUA(1) one of the other, so that
// the elimination's choice passes on through the next pivot, and the back
// substitution meets AC2's NaN at IMATUA(1); frequency 2's IMATUA(1) and
// IMATRA(2) are NaNs of opposite signs, and its IMATRA(1), finite, takes the
// back substitution's product. Every other coefficient is finite. Both ways
// round.
TEST(Solmat, KeepsTheReferencesNaNInEachProduct) {
#ifdef BARRACUDA_INSTRUMENTED
    GTEST_SKIP() << "Instrumentation changes how GCC compiles the port's statements.";
#endif
    fortran::Io io;
    constexpr int ndir = 4;
    constexpr int nfreq = 2;
    for (const bool swapped : {false, true}) {
        const float a = std::bit_cast<float>(swapped ? 0xFFC00000U : 0x7FC00000U);
        const float b = std::bit_cast<float>(swapped ? 0x7FC00000U : 0xFFC00000U);
        model::Modules m{};
        m.swcomm3.mdc = ndir;
        m.swcomm3.msc = nfreq;
        m.swcomm3.mcgrd = 3;
        m.swcomm3.kcgrd(1) = 2;
        differential::store(m);
        const auto bins = static_cast<std::size_t>(ndir) * static_cast<std::size_t>(nfreq);
        Systems in{std::vector<float>(bins * 3, 0.5F), std::vector<float>(bins, 1.F),
                   std::vector<float>(bins, 2.F), std::vector<float>(bins, 0.25F),
                   std::vector<float>(bins, 0.5F)};
        // Bin (ID, IS) is element ID - 1 + (IS - 1) * MDC.
        in.imatda[0] = a;
        in.imatua[0] = b;
        in.imatua[ndir] = a;
        in.imatra[ndir + 1] = b;
        const std::vector<int> idcmin = {1, 1};
        const std::vector<int> idcmax = {3, 2};
        Systems port = in;
        Systems ref = in;
        solmat(m, io, idcmin.data(), idcmax.data(), port.ac2.data(), port.imatra.data(),
               port.imatda.data(), port.imatua.data(), port.imatla.data());
        solmat_(idcmin.data(), idcmax.data(), ref.ac2.data(), ref.imatra.data(), ref.imatda.data(),
                ref.imatua.data(), ref.imatla.data());
        EXPECT_EQ(differential::mismatches<float>(port.ac2, ref.ac2), "")
            << (swapped ? "signs swapped" : "signs as set");
    }
}

}  // namespace
}  // namespace barracuda::swan
