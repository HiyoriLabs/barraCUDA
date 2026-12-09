// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSPEC against the reference: 2-D and 1-D spectra of absolute and of
// relative frequency, as NESTOUT writes them (SPRC), with and without
// currents, the time and the factor rho*g, at points that are dry, without
// depth, off the grid or behind an obstacle, and only this node's points
// in a parallel run, written to fort.<nref>; and to the request's file, which
// FOR opens when the unit is 0 and SWSPEC heads with the time, the kind of
// coordinates, the directions and the units, unless the run is at error
// level 4.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "output/swspec.hpp"
#include "quantity_names.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void swspec_(const char* rtype, int* oqi, const double* oqr, const int* mip,
                        const int* voqr, const float* voq, const float* ac2, float* acloc,
                        const float* spcsig, const float* spcdir, const float* dep2,
                        const int* kgrpnt, const int* cross, const int* ionod,
                        std::size_t rtype_len);

namespace barracuda::swan {
namespace {

struct Case {
    const char* rtype;
    int mdc;
    int msc;
    int nstatm;
    int inrhog;
    int icur;
    bool bnaut;
    bool parll;
    bool trace;
    int nref = 31;
    int kspher = 0;
    int leverr = 0;
};

TEST(Swspec, MatchesReference) {
    std::mt19937 rng(1719);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::vector<Case> cases = {
        {"SPEC", 24, 20, 0, 0, 0, false, false, true},
        {"SPEC", 36, 24, 1, 1, 1, true, false, false},
        {"SPRC", 18, 16, 1, 0, 1, false, false, false},
        {"SPRC", 24, 20, 0, 1, 0, true, true, false},
        {"SPE1", 24, 20, 1, 0, 1, true, false, true},
        {"SPE1", 12, 31, 0, 1, 0, false, false, false},
        {"SPR1", 24, 20, 0, 0, 1, false, false, false},
        {"SPR1", 36, 12, 1, 1, 0, true, true, false},
        {"SPEC", 24, 20, 1, 1, 0, false, false, false, 0, 1},
        {"SPRC", 18, 16, 0, 0, 1, true, false, false, 0, 0},
        {"SPE1", 24, 20, 1, 1, 1, false, false, false, 0, 1},
        {"SPR1", 12, 31, 0, 0, 0, true, false, false, 0, 0},
        {"SPEC", 12, 10, 1, 0, 0, false, false, false, 0, 0, 4},
    };
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        testing::set_quantity_names(m);
        const auto g = testing::spectral_grid(m, c.mdc, c.msc, 0.03F + (0.02F * unit(rng)),
                                              0.6F + (0.4F * unit(rng)), 0.F);
        auto& c3 = m.swcomm3;
        c3.mxc = 4;
        c3.myc = 3;
        c3.mcgrd = (c3.mxc * c3.myc) + 1;
        c3.depmin = 0.05F;
        c3.grav = 9.81F;
        c3.rho = 1025.F;
        c3.nstatm = c.nstatm;
        c3.icur = c.icur;
        c3.bnaut = c.bnaut;
        c3.dnorth = c.bnaut ? 90.F : 0.F;
        m.swcomm1.inrhog = c.inrhog;
        m.swcomm1.chtime = "19990421.064500";
        m.swcomm2.optg = 1;
        m.swcomm4.kspher = c.kspher;
        m.ocpcomm4.leverr = c.leverr;
        // FOR's unit numbers, as OCPINI sets them.
        m.ocpcomm4.iunmin = 0;
        m.ocpcomm4.iunmax = 99999;
        m.ocpcomm4.funlo = 21;
        m.ocpcomm4.funhi = 99999;
        m.outp_data.outp_files(7) = "spectra.out";
        m.ocpcomm4.printf = 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 1000 : 0;
        m.m_parall.iammaster = true;
        m.m_parall.parll = c.parll;
        m.m_parall.inode = 2;

        // Point 1 is SWAN's dummy point; some points are land, a few dry.
        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
        std::vector<float> ac2(nspec * mcgrd, 0.F);
        std::vector<float> dep2(mcgrd, 0.F);
        std::vector<int> kgrpnt(mcgrd - 1);
        for (std::size_t ip = 1; ip < mcgrd; ++ip) {
            const auto spectrum = testing::jonswap(g, 0.5F + (4.F * unit(rng)),
                                                   4.F + (12.F * unit(rng)), 6.3F * unit(rng), rng);
            std::copy(spectrum.begin(), spectrum.end(),
                      ac2.begin() + static_cast<std::ptrdiff_t>(ip * nspec));
            dep2[ip] = unit(rng) < 0.05F ? 0.02F : 0.5F + (60.F * unit(rng));
            kgrpnt[ip - 1] = unit(rng) < 0.08F ? 1 : static_cast<int>(ip) + 1;
        }

        // Columns: Xp, Yp, depth, the current's two components, and the
        // points' computational grid coordinates.
        std::vector<int> voqr(171, 0);
        voqr[0] = 1;
        voqr[1] = 2;
        voqr[3] = 3;
        voqr[4] = 4;
        voqr[23] = 6;
        voqr[24] = 7;
        constexpr int mip = 12;
        std::vector<float> voq(static_cast<std::size_t>(mip) * 7);
        const auto at = [&voq](int ip, int col) -> float& {
            return voq[static_cast<std::size_t>(((col - 1) * mip) + ip - 1)];
        };
        std::array<bool, 4 * static_cast<std::size_t>(mip)> cross{};
        std::vector<int> cross_ref(cross.size());
        std::vector<int> ionod(static_cast<std::size_t>(mip));
        for (int ip = 1; ip <= mip; ++ip) {
            at(ip, 1) = 1000.F * unit(rng);
            at(ip, 2) = 1000.F * unit(rng);
            // Depths of 0, negative, the exception value, or positive.
            const float u = unit(rng);
            float dep = 0.3F + (80.F * unit(rng));
            if (u < 0.1F) {
                dep = 0.F;
            } else if (u < 0.15F) {
                dep = -2.F;
            } else if (u < 0.25F) {
                dep = m.swcomm1.ovexcv(4);
            }
            at(ip, 3) = dep;
            at(ip, 4) = (3.F * unit(rng)) - 1.5F;
            at(ip, 5) = (3.F * unit(rng)) - 1.5F;
            at(ip, 6) = -0.3F + (3.6F * unit(rng));
            at(ip, 7) = -0.3F + (2.6F * unit(rng));
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t jc = (4 * static_cast<std::size_t>(ip - 1)) + k;
                cross[jc] = unit(rng) < 0.05F;
                cross_ref[jc] = static_cast<int>(cross[jc]);
            }
            ionod[static_cast<std::size_t>(ip - 1)] = unit(rng) < 0.5F ? 1 : 2;
        }

        const std::size_t nacloc = std::max(nspec, 3 * static_cast<std::size_t>(g.msc));
        std::vector<float> acloc(nacloc);
        for (float& value : acloc) {
            value = unit(rng);
        }
        std::vector<float> acloc_ref = acloc;
        std::vector<int> oqi = {c.nref, 7, 0, 0};
        std::vector<int> oqi_ref = oqi;
        const std::vector<double> oqr = {0., 0.};
        const std::string rtype = c.rtype;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                swspec_(rtype.data(), oqi_ref.data(), oqr.data(), &mip, voqr.data(), voq.data(),
                        ac2.data(), acloc_ref.data(), g.spcsig.data(), g.spcdir.data(), dep2.data(),
                        kgrpnt.data(), cross_ref.data(), ionod.data(), rtype.size());
                differential::load(after);
            },
            [&](fortran::Io& io) {
                swspec(m, io, rtype, oqi.data(), oqr.data(), mip, voqr.data(), voq.data(),
                       ac2.data(), acloc.data(), g.spcsig.data(), g.spcdir.data(), dep2.data(),
                       kgrpnt.data(), cross.data(), ionod.data());
            },
            [&] {
                std::string text = testing::joined(differential::differences(m, after));
                text += differential::mismatches<float>(acloc, acloc_ref);
                if (oqi != oqi_ref) {
                    text += "OQI differs\n";
                }
                return text;
            });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_TRUE(written.files.contains(c.nref == 0 ? "spectra.out" : "fort.31")) << icase;
        EXPECT_EQ(written.files.contains("fort.32"), c.trace) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
