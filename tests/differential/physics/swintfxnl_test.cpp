// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINTFXNL (swancom4.f) against the reference: the exact quadruplets at a
// point of SWAN's grid, after XNL_INIT has set up the grids of all points,
// for QUADRUPL 51, 52 and 53, at deep, shallow and dry points, an invalid
// IQUAD, and the error that XNL_MAIN returns when it only makes grids.

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/swintfxnl.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"

namespace barracuda::swan {
namespace {

TEST(Swintfxnl, MatchesReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 7, 10, 0.05F, 0.5F);
    const int ndir = g.ndir;
    const int nsig = g.nsig;
    // Point 1 is SWAN's dummy point.
    const std::vector<float> depths = {0.F, 60.F, 3.F, 6.F, 0.01F};
    const int ngrid = static_cast<int>(depths.size());
    // SPCDIR(:,1) holds the directions; the other columns are not read.
    std::vector<float> dir(static_cast<std::size_t>(ndir) * 6, -9.F);
    std::copy(g.angle.begin(), g.angle.end(), dir.begin());
    // AC2(MDC, MSC, MCGRD), a different sea at each point.
    std::mt19937 rng(5601);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::vector<float> aswan;
    for (int ig = 0; ig < ngrid; ++ig) {
        const std::vector<float> a = test::spectrum(g, 0.08F + (0.02F * static_cast<float>(ig)),
                                                    0.4F * static_cast<float>(ig), 2.F, 0.2F, rng);
        for (int is = 0; is < nsig; ++is) {
            for (int id = 0; id < ndir; ++id) {
                aswan.push_back(a[(static_cast<std::size_t>(id) * static_cast<std::size_t>(nsig)) +
                                  static_cast<std::size_t>(is)]);
            }
        }
    }
    const int icmax = 5;
    // IQUAD, and whether IQ_MAKE is 3, which has XNL_MAIN only make grids and
    // return an error.
    const std::vector<std::pair<int, bool>> kinds = {
        {51, false}, {52, false}, {53, false}, {50, false}, {52, true}};
    for (const auto& [iquad, make_only] : kinds) {
        for (int point = 2; point <= ngrid; ++point) {
            const std::vector<int> kcgrd = {point, 1, 2, 3, 1};
            std::vector<float> port(aswan.size(), -1.F);
            std::vector<float> reference = port;
            int port_error = -9;
            int ref_error = -9;
            test::Case c;
            c.open_units = true;
            c.setup = [&] {
                // XNL_INIT with the depths of all points but the dummy one,
                // as SWCOMP calls it.
                const std::vector<float> wet(depths.begin() + 1, depths.end());
                model::Modules m = test::initialised(g, iquad == 50 ? 1 : iquad - 50, wet);
                m.m_parall.inode = 1;
                if (make_only) {
                    m.m_xnldata.iq_make = 3;
                }
                std::filesystem::remove("xnl4v5.log");
                std::filesystem::remove("xnl4v5.prt");
                test::copy_to_sides();
                return m;
            };
            c.reference = [&] {
                swintfxnl_(aswan.data(), g.sigma.data(), dir.data(), &ndir, &nsig, &ngrid,
                           depths.data(), &iquad, reference.data(), kcgrd.data(), &icmax,
                           &ref_error);
            };
            c.port = [&](model::Modules& m, fortran::Io& io) {
                swintfxnl(m, io, aswan.data(), g.sigma.data(), dir.data(), ndir, nsig, ngrid,
                          depths.data(), iquad, port.data(), kcgrd.data(), icmax, port_error);
            };
            c.outputs = [&] {
                std::string report = differential::mismatches<float>(port, reference);
                if (port_error != ref_error) {
                    report += " ierror " + std::to_string(port_error) + " and " +
                              std::to_string(ref_error);
                }
                return report;
            };
            const std::string name = "IQUAD " + std::to_string(iquad) + ", point " +
                                     std::to_string(point) + (make_only ? ", make only" : "");
            EXPECT_EQ(test::compare(name, c), "") << name;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
