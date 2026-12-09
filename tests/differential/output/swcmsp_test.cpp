// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCMSP against the reference: 1-D and 2-D spectra, of relative and of
// absolute frequency, with and without currents and QCM, at output
// locations over small regular grids with land, dry points and obstacles,
// on and off the grid's edges, repeating and one-dimensional grids; an
// interval whose ends share one absolute frequency; and the test output of
// IOUTES 40, which both sides print to files of their own.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "output/swcmsp.hpp"
#include "quantities.hpp"
#include "spectra.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void swcmsp_(const int* otype, const float* xc, const float* yc, const float* ac2,
                        float* acloc, const float* spcsig, const float* dep, const float* dep2,
                        const float* ux, const float* uy, const float* ecos, const float* esin,
                        const float* ofac, const int* kgrpnt, const int* cross, int* ierr);

namespace barracuda::swan {
namespace {

struct Grid {
    int mxc;
    int myc;
    int kreptx;
    bool oned;
    int mdc;
    int msc;
};

TEST(Swcmsp, MatchesReference) {
    std::mt19937 rng(2078);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    constexpr int kPrintUnit = 53;
    differential::PrintUnit print(kPrintUnit, "swcmsp_test", "matches");
    int printed = 0;
    for (const auto& grid : {Grid{3, 3, 0, false, 24, 20}, Grid{4, 2, 1, false, 36, 31},
                             Grid{2, 2, 0, false, 12, 8}, Grid{5, 1, 0, true, 18, 24}}) {
        model::Modules m{};
        testing::set_quantities(m);
        const auto g = testing::spectral_grid(m, grid.mdc, grid.msc, 0.03F + 0.02F * unit(rng),
                                              0.6F + 0.4F * unit(rng), 0.F);
        auto& c3 = m.swcomm3;
        c3.mxc = grid.mxc;
        c3.myc = grid.myc;
        c3.mcgrd = grid.mxc * grid.myc + 1;
        c3.depmin = 0.05F;
        c3.grav = 9.81F;
        c3.oned = grid.oned;
        m.swcomm4.kreptx = grid.kreptx;
        m.swcomm2.optg = 1;
        m.ocpcomm4.printf = kPrintUnit;
        m.ocpcomm4.prtest = kPrintUnit;

        // Point 1 is SWAN's dummy point; some points are land, a few dry.
        // Spectra are JONSWAP-like, with directions facing away from the
        // mean and, at the lowest frequencies, whole frequencies empty; for
        // QCM, the same spectra with a small signed floor, so none is empty.
        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
        std::vector<float> ac2(nspec * mcgrd, 0.F);
        std::vector<float> ac2_qcm(nspec * mcgrd, 0.F);
        std::vector<float> dep2(mcgrd, 0.F);
        std::vector<int> kgrpnt(mcgrd - 1);
        for (std::size_t ip = 1; ip < mcgrd; ++ip) {
            const auto spectrum = testing::jonswap(g, 0.5F + 4.F * unit(rng),
                                                   4.F + 12.F * unit(rng), 6.3F * unit(rng), rng);
            for (std::size_t k = 0; k < nspec; ++k) {
                ac2[ip * nspec + k] = spectrum[k];
                ac2_qcm[ip * nspec + k] = spectrum[k] + 1.E-6F * (unit(rng) - 0.3F);
            }
            const float u = unit(rng);
            dep2[ip] = u < 0.03F ? 0.02F : 0.5F + 60.F * unit(rng);
            kgrpnt[ip - 1] = unit(rng) < 0.08F ? 1 : static_cast<int>(ip) + 1;
        }
        // A NaN bin at every point of the spectra with QC scattering, where
        // the 1-D spectrum's spread is then NaN, which MIN(...,1.) drops.
        for (std::size_t ip = 1; ip < mcgrd; ++ip) {
            ac2_qcm[(ip * nspec) + (nspec / 2)] = differential::kNaN;
        }
        const auto ndir = static_cast<std::ptrdiff_t>(grid.mdc);
        std::vector<float> ecos(g.spcdir.begin() + ndir, g.spcdir.begin() + 2 * ndir);
        std::vector<float> esin(g.spcdir.begin() + 2 * ndir, g.spcdir.begin() + 3 * ndir);

        // Locations over the grid, past its edges in x where it repeats, and
        // just inside and just outside the 0.01 margin around it.
        const float xlow = grid.kreptx == 0 ? -0.1F : -1.F;
        const float xhigh = static_cast<float>(grid.mxc) - (grid.kreptx == 0 ? 0.9F : 0.F);
        std::uniform_real_distribution<float> xs(xlow, xhigh);
        std::uniform_real_distribution<float> ys(-0.1F, static_cast<float>(grid.myc) - 0.9F);
        const std::array edges{-0.0101F, -0.0099F, 0.0099F, 0.0101F};
        const std::size_t nacloc = std::max(nspec, 3 * static_cast<std::size_t>(g.msc));
        int off_grid = 0;
        int empty_bins = 0;
        int absolute = 0;
        for (int icase = 0; icase < 400; ++icase) {
            const int otype = std::array{1, -1, 2, -2}[static_cast<std::size_t>(icase % 4)];
            c3.icur = pick(0, 2) == 0 ? 0 : 1;
            c3.iqcm = otype == -1 && c3.icur > 0 ? 0 : pick(0, 3) == 0 ? 1 : 0;
            c3.bnaut = pick(0, 1) == 1;
            c3.dnorth = c3.bnaut ? 90.F : 0.F;
            float xc = xs(rng);
            float yc = grid.oned ? 0.F : ys(rng);
            if (icase % 5 == 0) {
                const float e = edges[static_cast<std::size_t>(pick(0, 3))];
                if (pick(0, 1) == 0 && grid.kreptx == 0) {
                    xc = pick(0, 1) == 0 ? e : static_cast<float>(grid.mxc - 1) - e;
                } else {
                    yc = pick(0, 1) == 0 ? e : static_cast<float>(grid.myc - 1) - e;
                }
            }
            const float dep = 0.2F + 200.F * unit(rng) * unit(rng);
            const float ux = 3.F * unit(rng) - 1.5F;
            const float uy = 3.F * unit(rng) - 1.5F;
            m.swcomm4.ioutes = icase % 40 < 4 ? 40 : 0;
            const float ofac = pick(0, 1) == 0 ? 1.F : 1025.F * 9.81F;
            std::array<bool, 4> cross{};
            std::array<int, 4> cross_ref{};
            for (std::size_t jc = 0; jc < 4; ++jc) {
                cross[jc] = unit(rng) < 0.05F;
                cross_ref[jc] = static_cast<int>(cross[jc]);
            }
            const auto& spectra = c3.iqcm != 0 ? ac2_qcm : ac2;
            std::vector<float> acloc(nacloc);
            for (float& value : acloc) {
                value = unit(rng);
            }
            auto acloc_ref = acloc;
            differential::store(m);
            fortran::Io& io = print.io();

            int ierr = -5;
            swcmsp(m, io, otype, xc, yc, spectra.data(), acloc.data(), g.spcsig.data(), dep,
                   dep2.data(), ux, uy, ecos.data(), esin.data(), ofac, kgrpnt.data(), cross.data(),
                   ierr);
            int ierr_ref = -5;
            swcmsp_(&otype, &xc, &yc, spectra.data(), acloc_ref.data(), g.spcsig.data(), &dep,
                    dep2.data(), &ux, &uy, ecos.data(), esin.data(), &ofac, kgrpnt.data(),
                    cross_ref.data(), &ierr_ref);

            EXPECT_EQ(differential::mismatches<float>(acloc, acloc_ref), "") << icase;
            EXPECT_EQ(ierr, ierr_ref) << icase;
            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty()) << icase;
            const auto [port_text, reference_text] = print.appended();
            EXPECT_EQ(port_text, reference_text) << icase;
            printed += port_text.empty() ? 0 : 1;

            if (ierr_ref != 0) {
                ++off_grid;
            } else {
                absolute += static_cast<int>(c3.icur > 0 && otype < 0);
                if (std::abs(otype) == 1) {
                    empty_bins += static_cast<int>(std::count(
                        acloc_ref.begin(), acloc_ref.begin() + g.msc, m.swcomm1.ovexcv(22)));
                }
            }
        }
        EXPECT_GT(off_grid, 0);
        EXPECT_LT(off_grid, 300);
        EXPECT_GT(empty_bins, 0);
        EXPECT_GT(absolute, 40);
    }
    EXPECT_GT(printed, 20);
}

// A frequency's interval whose two ends have one absolute frequency, where
// SWCMSP spreads the energy as a density of the whole interval, with a share
// of 1 in each bin (swanout2.ftn:2316, 2351). EQREAL is exact equality there,
// which only a current against the waves at the speed that brings the ends
// together reaches: the floats about that speed hold one at which both ends
// round to the same OMEGA, as SWCMSP computes them.
TEST(Swcmsp, EndsOfOneAbsoluteFrequency) {
    constexpr int kPrintUnit = 53;
    differential::PrintUnit print(kPrintUnit, "swcmsp_test", "ends");
    model::Modules m{};
    testing::set_quantities(m);
    const auto g = testing::spectral_grid(m, 12, 20, 0.04F, 0.5F, 0.F);
    auto& c3 = m.swcomm3;
    c3.mxc = 2;
    c3.myc = 2;
    c3.mcgrd = 5;
    c3.depmin = 0.05F;
    c3.grav = 9.81F;
    c3.icur = 1;
    c3.iqcm = 0;
    m.swcomm2.optg = 1;
    m.swcomm4.ioutes = 40;
    m.ocpcomm4.printf = kPrintUnit;
    m.ocpcomm4.prtest = kPrintUnit;
    fortran::Io& io = print.io();

    // The first direction along x, whose current is then ux itself.
    const auto ndir = static_cast<std::ptrdiff_t>(g.mdc);
    std::vector<float> ecos(g.spcdir.begin() + ndir, g.spcdir.begin() + 2 * ndir);
    std::vector<float> esin(g.spcdir.begin() + 2 * ndir, g.spcdir.begin() + 3 * ndir);
    ecos[0] = 1.F;
    esin[0] = 0.F;
    constexpr float kDep = 20.F;
    bool found = false;
    float ux = 0.F;
    float omega = 0.F;
    // From the middle frequency up, so that the ends' absolute frequency,
    // about half their relative one, falls in a bin.
    for (std::size_t is = g.spcsig.size() / 2; is < g.spcsig.size() && !found; ++is) {
        std::array<float, 1> sig1{g.spcsig[is] / c3.frinth};
        std::array<float, 1> sig2{g.spcsig[is] * c3.frinth};
        std::array<float, 1> k1{};
        std::array<float, 1> k2{};
        std::array<float, 1> cg{};
        std::array<float, 1> n{};
        std::array<float, 1> nd{};
        kscip1(m, io, 1, sig1.data(), kDep, k1.data(), cg.data(), n.data(), nd.data());
        kscip1(m, io, 1, sig2.data(), kDep, k2.data(), cg.data(), n.data(), nd.data());
        const auto try_current = [&](float u) {
            if (sig1[0] + k1[0] * u == sig2[0] + k2[0] * u) {
                found = true;
                ux = u;
                omega = sig1[0] + k1[0] * u;
            }
        };
        float slower = -(sig2[0] - sig1[0]) / (k2[0] - k1[0]);
        float faster = slower;
        for (int step = 0; step < 1024 && !found; ++step) {
            try_current(slower);
            if (!found) {
                try_current(faster);
            }
            slower = std::nextafter(slower, 0.F);
            faster = std::nextafter(faster, -100.F);
        }
    }
    ASSERT_TRUE(found);
    ASSERT_GT(omega, g.spcsig.front() / c3.frinth);
    ASSERT_LT(omega, g.spcsig.back() * c3.frinth);

    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    const auto nspec = static_cast<std::size_t>(g.mdc) * static_cast<std::size_t>(g.msc);
    const std::vector<float> ac2(nspec * mcgrd, 1.E-3F);
    const std::vector<float> dep2(mcgrd, kDep);
    const std::vector<int> kgrpnt{2, 3, 4, 5};
    const std::array<bool, 4> cross{};
    const std::array<int, 4> cross_ref{};
    for (const int otype : {-1, -2}) {
        std::vector<float> acloc(std::max(nspec, 3 * static_cast<std::size_t>(g.msc)), 0.F);
        auto acloc_ref = acloc;
        differential::store(m);
        const float xc = 0.5F;
        const float yc = 0.5F;
        const float dep = kDep;
        const float uy = 0.F;
        const float ofac = 1.F;
        int ierr = -5;
        swcmsp(m, io, otype, xc, yc, ac2.data(), acloc.data(), g.spcsig.data(), dep, dep2.data(),
               ux, uy, ecos.data(), esin.data(), ofac, kgrpnt.data(), cross.data(), ierr);
        int ierr_ref = -5;
        swcmsp_(&otype, &xc, &yc, ac2.data(), acloc_ref.data(), g.spcsig.data(), &dep, dep2.data(),
                &ux, &uy, ecos.data(), esin.data(), &ofac, kgrpnt.data(), cross_ref.data(),
                &ierr_ref);
        EXPECT_EQ(differential::mismatches<float>(acloc, acloc_ref), "") << otype;
        EXPECT_EQ(ierr, 0) << otype;
        EXPECT_EQ(ierr_ref, 0) << otype;
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << otype;
    }
}

}  // namespace
}  // namespace barracuda::swan
