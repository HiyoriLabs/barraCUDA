// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets at a point as a device computes them
// (xnl_device.hpp), on the host and on the tables of xnl_tables.hpp: XNL_T13
// against Q_T13V4, through Q_GETLOCUS, at every configuration of the
// corpus's grid of 24 directions and 18 frequencies and of the study's of 36
// and 35; and XNL_POINT against SWINTFXNL on the corpus's grids, depths and
// seas, its first point on a cold module right after XNL_INIT. The build
// with BARRACUDA_REVERSED_CONCURRENT runs them with each DO CONCURRENT loop
// backwards.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/swintfxnl.hpp"
#include "physics/xnl_device.hpp"
#include "physics/xnl_tables.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern float __m_xnldata_MOD_q_depth;
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
}

namespace barracuda::swan {
namespace {

// Each configuration that Q_XNL4V4 may integrate, with symmetry on a full
// circle: k1 = (IK1, IA1), and k3 = (IK3, IA3) with IK3 from IK1 up.
template <typename F>
void each_configuration(int nkq, int naq, F&& f) {
    for (int ik1 = 1; ik1 <= nkq; ++ik1) {
        for (int ia1 = 1; ia1 <= naq; ++ia1) {
            for (int ik3 = ik1; ik3 <= nkq; ++ik3) {
                for (int ia3 = 1; ia3 <= naq; ++ia3) {
                    f(ik1, ia1, ik3, ia3);
                }
            }
        }
    }
}

struct T13Case {
    std::string name;
    int nsig = 0;
    int ndir = 0;
    float flow = 0.F;
    float fhigh = 0.F;
    int iquad = 1;
    std::vector<float> depths;
    // The depth of each class of the tables, in their order, at which
    // Q_CTRGRID reads its grid.
    std::vector<float> classes;
};

void expect_t13(const T13Case& t) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, t.nsig, t.ndir, t.flow, t.fhigh);
    const int ndepth = static_cast<int>(t.depths.size());
    std::vector<float> port;
    std::vector<float> reference;
    std::string refused = "not run";
    model::Modules before{};
    differential::sides::Case c;
    // The study's grid file is 27 MB, made in about a second.
    c.cpu_seconds = 900;
    c.file_bytes = rlim_t{64} << 20U;
    c.setup = [&] {
        before = test::initialised(g, t.iquad, t.depths);
        test::computation(before, g, t.iquad);
        // An action density N(kx, ky).
        std::mt19937 rng(5501);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
        const std::vector<float> n = test::spectrum(g, 0.12F, 1.F, 2.F, 0.3F, rng);
        std::copy(n.begin(), n.end(), before.m_xnldata.nspec.data());
        if (t.iquad == 3) {
            test::copy_to_sides();
        }
    };
    c.reference = [&] {
        differential::store(before);
        const int itask = 2;
        for (const float depth : t.classes) {
            __m_xnldata_MOD_q_depth = depth;
            int igrid = 0;
            __m_xnldata_MOD_q_ctrgrid(&itask, &igrid);
            each_configuration(g.nsig, g.ndir, [&](int ik1, int ia1, int ik3, int ia3) {
                float t13 = 0.F;
                float diagk1 = 0.F;
                float diagk3 = 0.F;
                __m_xnldata_MOD_q_t13v4(&ik1, &ia1, &ik3, &ia3, &t13, &diagk1, &diagk3);
                reference.push_back(t13);
            });
        }
    };
    c.port = [&](fortran::Io& io) {
        model::Modules& m = before;
        XnlTables tables;
        refused = xnl_tables(m, io, 0, t.depths.data(), ndepth, true, tables);
        const model::XnlView v = tables.view();
        for (int klass = 1; klass <= tables.classes; ++klass) {
            each_configuration(g.nsig, g.ndir, [&](int ik1, int ia1, int ik3, int ia3) {
                port.push_back(xnl_t13(v, klass, m.m_xnldata.nspec.data(), ik1, ia1, ik3, ia3));
            });
        }
    };
    c.differences = [&] {
        std::string report = refused;
        if (port.size() != reference.size()) {
            report += std::to_string(port.size()) + " and " + std::to_string(reference.size()) +
                      " configurations\n";
        }
        return report + differential::mismatches<float>(port, reference);
    };
    EXPECT_EQ(differential::sides::compare(t.name, c), "") << t.name;
}

// 98,496 configurations at 24 directions and 18 frequencies, those of the
// corpus, for deep water and for three depths; 816,480 at 36 and 35.
TEST(XnlT13, MatchesQT13v4AtEveryConfiguration) {
    expect_t13({.name = "corpus, deep",
                .nsig = 18,
                .ndir = 24,
                .flow = 0.05F,
                .fhigh = 0.6F,
                .iquad = 1,
                .depths = {50.F},
                .classes = {2000.F}});
    expect_t13({.name = "corpus, finite depth",
                .nsig = 18,
                .ndir = 24,
                .flow = 0.05F,
                .fhigh = 0.6F,
                .iquad = 3,
                .depths = {3.F, 6.F, 10.F},
                .classes = {3.F, 6.F, 10.F}});
    expect_t13({.name = "study, deep",
                .nsig = 35,
                .ndir = 36,
                .flow = 0.04F,
                .fhigh = 1.F,
                .iquad = 1,
                .depths = {50.F},
                .classes = {2000.F}});
}

struct PointCase {
    std::string name;
    int iquad = 1;
    // DEP2(MCGRD), the dummy point's first.
    std::vector<float> depths;
};

// SWINTFXNL at each wet point of a grid, one after another, and the point
// routine of the device at each, on tables made from the module state that
// XNL_INIT left, before the first point. The port's SWINTFXNL then runs at
// the point too, so that the module states of the sides agree.
void expect_points(const PointCase& p) {
    model::Modules start{};
    test::set_constants(start);
    // The corpus's spectral grid: CIRCLE 24 0.05 0.6 17.
    const test::XnlGrid g = test::xnl_grid(start, 18, 24, 0.05F, 0.6F);
    const int ndir = g.ndir;
    const int nsig = g.nsig;
    const int ngrid = static_cast<int>(p.depths.size());
    const int iqtype = 50 + p.iquad;
    const int icmax = 5;
    std::vector<float> dir(static_cast<std::size_t>(ndir) * 6, -9.F);
    std::copy(g.angle.begin(), g.angle.end(), dir.begin());
    // AC2(MDC, MSC, MCGRD): wind seas of the corpus's 10 to 12 m/s, from
    // turning directions, and at every third point a swell too.
    std::mt19937 rng(5602);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::vector<float> aswan;
    for (int ig = 0; ig < ngrid; ++ig) {
        std::vector<float> a = test::spectrum(g, 0.1F + (0.01F * static_cast<float>(ig % 5)),
                                              0.3F * static_cast<float>(ig), 3.F, 0.2F, rng);
        if (ig % 3 == 2) {
            const std::vector<float> swell = test::spectrum(g, 0.07F, 2.F, 8.F, 0.1F, rng);
            for (std::size_t i = 0; i < a.size(); ++i) {
                a[i] += swell[i];
            }
        }
        for (int is = 0; is < nsig; ++is) {
            for (int id = 0; id < ndir; ++id) {
                aswan.push_back(a[(static_cast<std::size_t>(id) * static_cast<std::size_t>(nsig)) +
                                  static_cast<std::size_t>(is)]);
            }
        }
    }
    std::vector<int> wet;
    for (int kc = 2; kc <= ngrid; ++kc) {
        if (p.depths[static_cast<std::size_t>(kc - 1)] > start.swcomm3.depmin) {
            wet.push_back(kc);
        }
    }
    const std::vector<float> init_depths(p.depths.begin() + 1, p.depths.end());
    std::vector<float> reference(aswan.size(), -1.F);
    std::vector<float> port = reference;
    std::vector<float> synced = reference;
    std::vector<int> reference_errors;
    std::vector<int> port_errors;
    std::string refused = "not run";
    float cold_q_scale = -1.F;
    test::Case c;
    c.open_units = true;
    c.setup = [&] {
        model::Modules m = test::initialised(g, p.iquad, init_depths);
        test::computation(m, g, p.iquad);
        m.m_parall.inode = 1;
        std::filesystem::remove("xnl4v5.log");
        std::filesystem::remove("xnl4v5.prt");
        test::copy_to_sides();
        return m;
    };
    c.reference = [&] {
        for (const int kc : wet) {
            const std::vector<int> kcgrd = {kc, 1, 1, 1, 1};
            int ierror = -9;
            swintfxnl_(aswan.data(), g.sigma.data(), dir.data(), &ndir, &nsig, &ngrid,
                       p.depths.data(), &iqtype, reference.data(), kcgrd.data(), &icmax, &ierror);
            reference_errors.push_back(ierror);
        }
    };
    c.port = [&](model::Modules& m, fortran::Io& io) {
        cold_q_scale = m.m_xnldata.q_scale;
        XnlTables tables;
        refused = xnl_tables(m, io, 0, init_depths.data(), ngrid - 1, true, tables);
        if (!refused.empty()) {
            return;
        }
        const model::XnlView v = tables.view();
        for (const int kc : wet) {
            const std::vector<int> kcgrd = {kc, 1, 1, 1, 1};
            int ierror = -9;
            xnl_point(m, io, v, aswan.data(), g.sigma.data(), dir.data(), ndir, nsig, ngrid,
                      p.depths.data(), iqtype, port.data(), kcgrd.data(), icmax, ierror);
            port_errors.push_back(ierror);
            swintfxnl(m, io, aswan.data(), g.sigma.data(), dir.data(), ndir, nsig, ngrid,
                      p.depths.data(), iqtype, synced.data(), kcgrd.data(), icmax, ierror);
        }
    };
    c.outputs = [&] {
        std::string report = refused + differential::mismatches<float>(port, reference);
        if (port_errors != reference_errors) {
            report += "ierror differs\n";
        }
        // Q_SCALE is 0 until Q_XNL4V4 sets it, but the first point has a
        // transfer all the same.
        const auto first = port.begin() + (static_cast<std::ptrdiff_t>(wet.front() - 1) *
                                           static_cast<std::ptrdiff_t>(ndir * nsig));
        if (cold_q_scale != 0.F ||
            std::all_of(first, first + (static_cast<std::ptrdiff_t>(ndir) * nsig),
                        [](float s) { return s == 0.F; })) {
            report += "no transfer at the first point, on a cold module\n";
        }
        return report;
    };
    EXPECT_EQ(test::compare(p.name, c), "") << p.name;
}

// The depths of the corpus's xnl-deep (51 and 52) and xnl-finite-depth (53),
// and shallow water for the depth scaling of 52.
TEST(XnlPoint, MatchesSwintfxnl) {
    const std::vector<float> deep = {-1.F, 40.F, 45.F, 50.F, 55.F, 60.F, 42.F, 47.F,
                                     52.F, 57.F, 62.F, 44.F, 49.F, 54.F, 59.F, 64.F};
    expect_points({.name = "QUAD 51", .iquad = 1, .depths = deep});
    expect_points({.name = "QUAD 52", .iquad = 2, .depths = deep});
    expect_points(
        {.name = "QUAD 52, shallow", .iquad = 2, .depths = {-1.F, 2.F, 3.5F, 5.F, 8.F, 0.02F}});
    expect_points(
        {.name = "QUAD 53", .iquad = 3, .depths = {-1.F, 10.F, 8.F, 6.F, 5.F, 4.F, 3.F, -1.F}});
}

}  // namespace
}  // namespace barracuda::swan
