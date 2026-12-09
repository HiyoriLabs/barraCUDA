// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWODDC against the reference: every known point set type, frames with
// and without the frame's own direction convention, and names that are,
// or only nearly are, COMPGRID.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <string_view>
#include <vector>

#include "fortran/io.hpp"
#include "output/swoddc.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swoddc_(const int* opi, const float* opr, const char* psname, const char* pstype,
                        int* mip, int* mxk, int* myk, float* xnlen, float* ynlen, int* mxn,
                        int* myn, float* xpcn, float* ypcn, float* alpcn, const float* xcgrid,
                        const float* ycgrid, const char* rtype, std::size_t psname_len,
                        std::size_t pstype_len, std::size_t rtype_len);

namespace barracuda::swan {
namespace {

constexpr float kPi = 3.14159265F;

TEST(Swoddc, MatchesReference) {
    std::mt19937 rng(887);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    const auto coordinate = [&] { return 2.E5F * unit(rng) - 1.E5F; };
    const std::array pstypes{'F', 'H', 'C', 'P', 'N', 'U'};
    const std::array psnames{std::string_view("COMPGRID"), std::string_view("COMPGRID    "),
                             std::string_view("COMPGRI"),  std::string_view("COMPGRIDS"),
                             std::string_view("BUOYS"),    std::string_view("compgrid")};
    const std::array outpar4{0.F, 1.F, 1.F, 0.99999994F, 1.00000012F, 2.F};

    model::Modules m{};
    m.swcomm3.mxc = 3;
    m.swcomm3.myc = 2;
    const std::vector<float> xcgrid(6, 0.F);
    const std::vector<float> ycgrid(6, 0.F);
    for (int icase = 0; icase < 2000; ++icase) {
        auto& c = m.swcomm1;
        c.outpar(4) =
            outpar4[static_cast<std::size_t>(pick(0, static_cast<int>(outpar4.size()) - 1))];
        // Leftovers of an earlier output request, kept where SWODDC sets nothing.
        for (float* v : {&c.alpq, &c.cospq, &c.sinpq, &c.alcq, &c.coscq, &c.sincq, &c.xpq, &c.ypq,
                         &c.xqp, &c.yqp, &c.dxk, &c.dyk}) {
            *v = unit(rng);
        }
        m.outp_data.lcompgrd = pick(0, 1) == 1;

        const char pstype =
            pstypes[static_cast<std::size_t>(pick(0, static_cast<int>(pstypes.size()) - 1))];
        const auto psname =
            psnames[static_cast<std::size_t>(pick(0, static_cast<int>(psnames.size()) - 1))];
        // Frames of 2 to 101 points a side, sometimes a single row; a frame
        // one point wide divides its length by zero.
        const int mxk0 = icase % 50 == 0 ? 1 : pick(2, 101);
        const std::array opi{mxk0, pick(0, 3) == 0 ? 1 : pick(2, 101)};
        const std::array opr{coordinate(), coordinate(), icase % 100 == 0 ? 0.F : 1.E4F * unit(rng),
                             1.E4F * unit(rng), (4.F * unit(rng) - 1.F) * kPi};
        const std::string_view rtype = pick(0, 1) == 0 ? "TABL" : "PLOT";
        differential::store(m);
        fortran::Io io;

        // Outputs a type leaves alone start equal on both sides.
        const int mip0 = pick(1, 500);
        std::array<int, 5> ints{mip0, pick(0, 9), pick(0, 9), pick(0, 9), pick(0, 9)};
        std::array<float, 5> reals{unit(rng), unit(rng), unit(rng), unit(rng), unit(rng)};
        auto ints_ref = ints;
        auto reals_ref = reals;
        swoddc(m, io, opi.data(), opr.data(), psname, pstype, ints[0], ints[1], ints[2], reals[0],
               reals[1], ints[3], ints[4], reals[2], reals[3], reals[4], xcgrid.data(),
               ycgrid.data(), rtype);
        swoddc_(opi.data(), opr.data(), psname.data(), &pstype, &ints_ref[0], &ints_ref[1],
                &ints_ref[2], &reals_ref[0], &reals_ref[1], &ints_ref[3], &ints_ref[4],
                &reals_ref[2], &reals_ref[3], &reals_ref[4], xcgrid.data(), ycgrid.data(),
                rtype.data(), psname.size(), 1, rtype.size());

        EXPECT_EQ(differential::mismatches<int>(ints, ints_ref), "") << icase;
        EXPECT_EQ(differential::mismatches<float>(reals, reals_ref), "") << icase;
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
