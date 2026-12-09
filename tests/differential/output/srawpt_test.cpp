// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SRAWPT against the reference: the partitions of every point of a frame,
// written to fort.31, with and without the time, in Cartesian and
// spherical coordinates, with nautical and Cartesian directions (rotated
// by the grid's angle), winds and currents from every quadrant and none at
// all, 0 to 10 partitions (from whole and fractional counts), points left
// out for an exception value of Hsig, RTpeak or Dir, empty frames, and the
// trace; and NPART without a column.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "output/srawpt.hpp"
#include "quantities.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void srawpt_(const int* nref, const int* voqr, const float* voq, const int* mxk,
                        const int* myk);

namespace barracuda::swan {
namespace {

struct Case {
    int mxk;
    int myk;
    int nstatm;
    int kspher;
    bool bnaut;
    float alcq;
    float dnorth;
    bool trace;
};

TEST(Srawpt, MatchesReference) {
    std::mt19937 rng(983);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::vector<Case> cases = {
        {4, 3, 0, 0, false, 0.F, 90.F, false},   {3, 4, 1, 0, true, 0.F, 90.F, false},
        {5, 2, 1, 1, false, 0.6F, 90.F, true},   {2, 5, 0, 1, true, -1.2F, 75.F, false},
        {6, 2, 1, 0, false, -2.9F, 90.F, false}, {1, 1, 0, 0, true, 0.F, 90.F, true},
        {0, 3, 1, 0, false, 0.F, 90.F, true},    {3, 0, 0, 0, false, 0.F, 90.F, false},
    };
    // Each quantity's column; the wind (26) and current (5) take two.
    std::vector<int> voqr(171, 0);
    int ncol = 0;
    for (const int ivtype : {1, 2, 4, 5, 10, 12, 13, 16, 17, 26, 171}) {
        voqr[ivtype - 1] = ++ncol;
        if (ivtype == 5 || ivtype == 26) {
            ++ncol;
        }
    }
    for (int ivtype = 100; ivtype <= 159; ++ivtype) {
        voqr[ivtype - 1] = ++ncol;
    }
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        testing::set_quantities(m);
        m.swcomm1.chtime = "19990421.064500";
        m.swcomm1.alcq = c.alcq;
        m.swcomm3.pi = 3.14159265F;
        m.swcomm3.nstatm = c.nstatm;
        m.swcomm3.bnaut = c.bnaut;
        m.swcomm3.dnorth = c.dnorth;
        m.swcomm4.kspher = c.kspher;
        m.ocpcomm4.printf = 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
        m.m_parall.iammaster = true;

        const int npoints = c.mxk * c.myk;
        std::vector<float> voq(static_cast<std::size_t>(npoints) * static_cast<std::size_t>(ncol));
        const auto at = [&](int ip, int column) -> float& {
            return voq[(static_cast<std::size_t>(column - 1) * static_cast<std::size_t>(npoints)) +
                       static_cast<std::size_t>(ip - 1)];
        };
        const auto uniform = [&](float low, float high) {
            return low + ((high - low) * unit(rng));
        };
        for (int ip = 1; ip <= npoints; ++ip) {
            const bool spherical = c.kspher == 1;
            at(ip, voqr[0]) = spherical ? uniform(-180.F, 180.F) : uniform(-2.e4F, 9.e4F);
            at(ip, voqr[1]) = spherical ? uniform(-90.F, 90.F) : uniform(-2.e4F, 9.e4F);
            at(ip, voqr[3]) = uniform(0.F, 120.F);
            at(ip, voqr[9]) = uniform(0.F, 12.F);
            at(ip, voqr[11]) = uniform(0.F, 25.F);
            at(ip, voqr[12]) = uniform(0.F, 360.F);
            at(ip, voqr[15]) = uniform(0.F, 80.F);
            at(ip, voqr[16]) = uniform(0.F, 400.F);
            // Every quadrant, the axes, and calm water and air.
            for (const int vector : {voqr[4], voqr[25]}) {
                const int kind = (ip + vector) % 7;
                const float x = uniform(-20.F, 20.F);
                const float y = uniform(-20.F, 20.F);
                at(ip, vector) = kind == 0 ? 0.F : (kind == 1 ? -3.F : x);
                at(ip, vector + 1) = kind == 0 ? 0.F : (kind == 2 ? 0.F : y);
            }
            // Whole and fractional counts of 0 to 10 partitions.
            const int npart = (ip * 3) % 11;
            at(ip, voqr[170]) = static_cast<float>(npart) + (ip % 2 == 0 ? 0.F : 0.6F);
            for (int ivtype = 100; ivtype <= 159; ++ivtype) {
                at(ip, voqr[ivtype - 1]) = uniform(0.F, ivtype < 110 ? 8.F : 400.F);
            }
            // Points left out: an exception value of Hsig, RTpeak or Dir.
            if (ip % 5 == 2) {
                at(ip, voqr[9]) = m.swcomm1.ovexcv(10);
            } else if (ip % 5 == 3 && ip > 5) {
                at(ip, voqr[11]) = m.swcomm1.ovexcv(12);
            } else if (ip % 5 == 4 && ip > 5) {
                at(ip, voqr[12]) = m.swcomm1.ovexcv(13);
            }
        }

        const int nref = 31;
        const int mxk = c.mxk;
        const int myk = c.myk;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                srawpt_(&nref, voqr.data(), voq.data(), &mxk, &myk);
                differential::load(after);
            },
            [&](fortran::Io& io) { srawpt(m, io, nref, voqr.data(), voq.data(), mxk, myk); },
            [&] { return testing::joined(differential::differences(m, after)); });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_EQ(written.files.contains("fort.31"), npoints > 0) << icase;
        EXPECT_EQ(written.files.contains("fort.32"), c.trace) << icase;
    }
}

// NPART without a column, as a BLOCK command that names it but not
// PARTITION leaves it: SWAN reads VOQ(IP,0), before VOQ, where the reference
// here finds a column of zeros, as it did in outputs/requests.
TEST(Srawpt, ReadsZeroForAQuantityWithoutAColumn) {
    model::Modules m{};
    testing::set_quantities(m);
    m.swcomm1.chtime = "19990421.064500";
    m.swcomm3.pi = 3.14159265F;
    m.ocpcomm4.printf = 33;
    m.ocpcomm4.prtest = 32;
    m.ocpcomm4.screen = 34;
    m.m_parall.iammaster = true;
    std::vector<int> voqr(171, 0);
    int ncol = 0;
    for (const int ivtype : {1, 2, 4, 5, 10, 12, 13, 16, 17, 26}) {
        voqr[ivtype - 1] = ++ncol;
        if (ivtype == 5 || ivtype == 26) {
            ++ncol;
        }
    }
    for (int ivtype = 100; ivtype <= 159; ++ivtype) {
        voqr[ivtype - 1] = ++ncol;
    }
    const int mxk = 3;
    const int myk = 2;
    const auto npoints = static_cast<std::size_t>(mxk) * static_cast<std::size_t>(myk);
    std::vector<float> columns(npoints * static_cast<std::size_t>(ncol + 1), 0.F);
    float* const voq = columns.data() + npoints;
    for (std::size_t i = 0; i < npoints * static_cast<std::size_t>(ncol); ++i) {
        voq[i] = 1.F + (0.25F * static_cast<float>(i % 97));
    }

    const int nref = 31;
    model::Modules after{};
    const auto written = testing::compare_writers(
        "no-npart",
        [&] {
            differential::store(m);
            srawpt_(&nref, voqr.data(), voq, &mxk, &myk);
            differential::load(after);
        },
        [&](fortran::Io& io) { srawpt(m, io, nref, voqr.data(), voq, mxk, myk); },
        [&] { return testing::joined(differential::differences(m, after)); });
    EXPECT_EQ(written.differences, "");
    EXPECT_TRUE(written.files.contains("fort.31"));
}

}  // namespace
}  // namespace barracuda::swan
