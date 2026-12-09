// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWFLXD against the reference, on the full circle and in a sector, with
// several kappas (XKAP, PNUMS(6)), ISSTOP at the lowest, a middle or the
// highest frequency, and direction ranges that cover all directions, part of
// them, or wrap around the circle. The velocities at the edges of a sector
// are sometimes zero of either sign, which sets the sign of LEAKC1, and in
// some samples the action densities are small enough for the 1E-12 in the
// limiter's ratios to matter. Sector ranges often start at the second
// direction, whose lower face has only one neighbour below. The matrices start from zero or from earlier
// terms, and LEAKC1 from garbage.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/swflxd.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void swflxd_(const float* cad, float* imatla, float* imatda, float* imatua,
                        float* imatra, const float* ac2, const float* dd, const int* anybin,
                        float* leakc1, const int* idcmin, const int* idcmax, const int* isstop);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imatla, imatda, imatua, imatra, leakc1;
};

TEST(Swflxd, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.msc = 12;
    c3.icmax = 5;
    c3.mcgrd = 10;
    c3.kcgrd(1) = 7;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    // Mostly in (0, 1], but sometimes exactly 0 or 1.
    const auto fraction = [&] {
        const float u = unit(rng);
        return u < 0.125F ? 0.F : (u < 0.25F ? 1.F : u);
    };
    // Mostly in [-2, 2], but sometimes zero of either sign.
    const auto velocity = [&] {
        const float u = unit(rng);
        if (u < 0.05F) {
            return 0.F;
        }
        if (u < 0.1F) {
            return -0.F;
        }
        return uniform(-2.F, 2.F);
    };

    const int msc = c3.msc;
    constexpr std::size_t max_bins = std::size_t{36} * 12;
    std::array<bool, max_bins> anybin{};
    // LEAKC1 written at the lower and the upper edge of a sector, and at the
    // lower edge from a velocity of -0.
    int lower_leaks = 0;
    int upper_leaks = 0;
    int negative_zero_leaks = 0;
    // Lower faces of the second direction of a sector, with an open bin
    // below.
    int second_direction_faces = 0;

    for (const bool fulcir : {true, false}) {
        c3.fulcir = fulcir;
        for (const int mdc : {36, 30}) {
            c3.mdc = mdc;
            const auto bins = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
            const auto at = [&](int id, int is) {
                return static_cast<std::size_t>(id - 1) +
                       (static_cast<std::size_t>(mdc) * static_cast<std::size_t>(is - 1));
            };
            std::vector<float> cad(bins * static_cast<std::size_t>(c3.icmax));
            std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd));
            std::vector<int> anybin_ref(bins);
            std::vector<int> idcmin(static_cast<std::size_t>(msc));
            std::vector<int> idcmax(static_cast<std::size_t>(msc));
            for (const float xkap : {-1.F, 0.F, 0.5F, 1.F}) {
                c3.pnums(6) = xkap;
                for (int sample = 0; sample < 6; ++sample) {
                    for (float& c : cad) {
                        c = velocity();
                    }
                    for (int is = 1; is <= msc; ++is) {
                        for (const int id : {1, mdc}) {
                            const float u = unit(rng);
                            if (u < 0.25F) {
                                cad[at(id, is)] = 0.F;
                            } else if (u < 0.5F) {
                                cad[at(id, is)] = -0.F;
                            }
                        }
                    }
                    const float scale = sample % 3 == 2 ? 1.E-11F : 1.F;
                    for (float& a : ac2) {
                        a = scale * fraction();
                    }
                    for (std::size_t i = 0; i < bins; ++i) {
                        anybin.at(i) = unit(rng) < 0.7F;
                        anybin_ref[i] = anybin.at(i) ? 1 : 0;
                    }
                    // All directions, or part of them; on the full circle the
                    // part may wrap around.
                    for (std::size_t i = 0; i < idcmin.size(); ++i) {
                        if (i % 3 == 0) {
                            idcmin[i] = 1;
                            idcmax[i] = mdc;
                        } else if (fulcir) {
                            idcmin[i] = static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) -
                                        (mdc / 2);
                            idcmax[i] = idcmin[i] - 1 +
                                        static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
                        } else {
                            // Often from the second direction, whose lower
                            // face has one neighbour below it but not two.
                            idcmin[i] =
                                unit(rng) < 0.25F
                                    ? 2
                                    : 1 + static_cast<int>(rng() % static_cast<unsigned>(mdc));
                            idcmax[i] = idcmin[i] - 1 +
                                        static_cast<int>(
                                            rng() % static_cast<unsigned>(mdc - idcmin[i] + 2));
                        }
                    }
                    // In one sample, densities that fall by 1.E-12 over four
                    // directions up to just past the first of each sweep, so
                    // that the ratios of its lower face are 0/0: NaN, with
                    // every density finite. The direction below is left out of
                    // the sweep, so that the face's correction enters the
                    // equations.
                    if (sample == 4) {
                        constexpr float step = 1.E-12F;
                        const auto bin = [&](int iddum, int is) {
                            return at((((iddum - 1) % mdc) + mdc) % mdc + 1, is);
                        };
                        for (int is = 1; is <= msc; ++is) {
                            const int first = idcmin[static_cast<std::size_t>(is - 1)];
                            if (!fulcir && first <= 2) {
                                continue;
                            }
                            for (std::size_t spectrum = 0; spectrum < ac2.size();
                                 spectrum += bins) {
                                ac2[spectrum + bin(first - 2, is)] = 2.F * step;
                                ac2[spectrum + bin(first - 1, is)] = step;
                                ac2[spectrum + bin(first, is)] = 0.F;
                                ac2[spectrum + bin(first + 1, is)] = -step;
                            }
                            anybin.at(bin(first, is)) = true;
                            anybin_ref[bin(first, is)] = 1;
                            anybin.at(bin(first - 1, is)) = false;
                            anybin_ref[bin(first - 1, is)] = 0;
                        }
                    }
                    const int isstop =
                        sample % 2 == 0
                            ? msc
                            : (sample == 1
                                   ? 1
                                   : 2 + static_cast<int>(rng() % static_cast<unsigned>(msc - 2)));
                    const float dd = uniform(0.05F, 0.3F);
                    // As ACTION leaves them, or with earlier terms.
                    const auto draw = [&] {
                        std::vector<float> a(bins, 0.F);
                        if (sample % 2 == 1) {
                            for (float& x : a) {
                                x = uniform(-1.F, 1.F);
                            }
                        }
                        return a;
                    };
                    std::vector<float> leakc1(bins);
                    for (float& x : leakc1) {
                        x = uniform(-1.F, 1.F);
                    }
                    Matrices port{draw(), draw(), draw(), draw(), leakc1};
                    Matrices ref = port;

                    differential::store(m);
                    swflxd(m, io, cad.data(), port.imatla.data(), port.imatda.data(),
                           port.imatua.data(), port.imatra.data(), ac2.data(), dd, anybin.data(),
                           port.leakc1.data(), idcmin.data(), idcmax.data(), isstop);
                    swflxd_(cad.data(), ref.imatla.data(), ref.imatda.data(), ref.imatua.data(),
                            ref.imatra.data(), ac2.data(), &dd, anybin_ref.data(),
                            ref.leakc1.data(), idcmin.data(), idcmax.data(), &isstop);
                    for (int is = 1; is <= msc; ++is) {
                        const float lower = ref.leakc1[at(1, is)];
                        lower_leaks += lower != leakc1[at(1, is)] ? 1 : 0;
                        negative_zero_leaks += lower == 0.F && !std::signbit(lower) ? 1 : 0;
                        upper_leaks += ref.leakc1[at(mdc, is)] != leakc1[at(mdc, is)] ? 1 : 0;
                        const auto i = static_cast<std::size_t>(is - 1);
                        second_direction_faces += !fulcir && is <= isstop && idcmin[i] == 2 &&
                                                          idcmax[i] >= 2 && anybin.at(at(2, is)) &&
                                                          !anybin.at(at(1, is))
                                                      ? 1
                                                      : 0;
                    }
                    const auto label = ::testing::Message()
                                       << (fulcir ? "circle" : "sector") << ", MDC " << mdc
                                       << ", XKAP " << xkap << ", sample " << sample;
                    EXPECT_EQ(differential::mismatches<float>(port.imatla, ref.imatla), "")
                        << "IMATLA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                        << "IMATDA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatua, ref.imatua), "")
                        << "IMATUA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                        << "IMATRA, " << label;
                    EXPECT_EQ(differential::mismatches<float>(port.leakc1, ref.leakc1), "")
                        << "LEAKC1, " << label;
                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty()) << label;
                }
            }
        }
    }
    EXPECT_GT(lower_leaks, 50);
    EXPECT_GT(upper_leaks, 50);
    EXPECT_GT(negative_zero_leaks, 10);
    EXPECT_GT(second_direction_faces, 8);
}

// TESTFL with ITEST 80: the coefficients of each direction swept, written to
// PRINT, on the full circle across its wrap and in a sector.
TEST(Swflxd, WritesTestOutput) {
    constexpr int kPrintUnit = 51;
    differential::PrintUnit print(kPrintUnit, "swflxd_test", "writes_test_output");
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.msc = 12;
    c3.icmax = 5;
    c3.mcgrd = 10;
    c3.kcgrd(1) = 7;
    c3.pnums(6) = 0.5F;
    m.swcomm4.testfl = true;
    m.ocpcomm4.itest = 80;
    m.ocpcomm4.printf = kPrintUnit;

    std::mt19937 rng(4152);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const int msc = c3.msc;
    for (const bool fulcir : {true, false}) {
        c3.fulcir = fulcir;
        c3.mdc = fulcir ? 36 : 30;
        const int mdc = c3.mdc;
        const auto bins = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
        std::vector<float> cad(bins * static_cast<std::size_t>(c3.icmax));
        for (float& c : cad) {
            c = -2.F + (4.F * unit(rng));
        }
        std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd));
        for (float& a : ac2) {
            a = unit(rng);
        }
        std::array<bool, std::size_t{36} * 12> anybin{};
        std::vector<int> anybin_ref(bins);
        for (std::size_t i = 0; i < bins; ++i) {
            anybin.at(i) = unit(rng) < 0.7F;
            anybin_ref[i] = anybin.at(i) ? 1 : 0;
        }
        // On the full circle from the last directions across the wrap; in
        // the sector, all but its edges.
        const std::vector<int> idcmin(static_cast<std::size_t>(msc), fulcir ? -3 : 2);
        const std::vector<int> idcmax(static_cast<std::size_t>(msc), fulcir ? 5 : mdc - 1);
        const int isstop = msc - 2;
        const float dd = 0.1F;
        std::vector<float> leakc1(bins);
        for (float& x : leakc1) {
            x = unit(rng);
        }
        const std::vector<float> zero(bins, 0.F);
        Matrices port{zero, zero, zero, zero, leakc1};
        Matrices ref = port;

        differential::store(m);
        swflxd(m, print.io(), cad.data(), port.imatla.data(), port.imatda.data(),
               port.imatua.data(), port.imatra.data(), ac2.data(), dd, anybin.data(),
               port.leakc1.data(), idcmin.data(), idcmax.data(), isstop);
        swflxd_(cad.data(), ref.imatla.data(), ref.imatda.data(), ref.imatua.data(),
                ref.imatra.data(), ac2.data(), &dd, anybin_ref.data(), ref.leakc1.data(),
                idcmin.data(), idcmax.data(), &isstop);
        const std::string label = fulcir ? "circle" : "sector";
        EXPECT_EQ(differential::mismatches<float>(port.imatla, ref.imatla), "") << label;
        EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "") << label;
        EXPECT_EQ(differential::mismatches<float>(port.imatua, ref.imatua), "") << label;
        EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "") << label;
        EXPECT_EQ(differential::mismatches<float>(port.leakc1, ref.leakc1), "") << label;
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << label;
        EXPECT_NE(reference_text.find("matrix coefficients in SWFLXD"), std::string::npos) << label;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << label;
    }
}

}  // namespace
}  // namespace barracuda::swan
