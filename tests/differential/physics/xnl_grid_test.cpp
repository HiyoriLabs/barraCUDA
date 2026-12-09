// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The interaction grid of M_XNLDATA (mod_xnl4v5.f90) against the
// reference: Q_INIT on full circles and sectors in deep and shallow water;
// Q_MAKEGRID with each setting of the loci and their weights; Q_CTRGRID
// checking, reading and making grid files, and refusing an invalid
// dispersion relation; Q_SEARCHGRID looking for the nearest grid file
// below and above a depth; and Q_NEAREST. Each case compares the module
// state and every file left, the BQF files among them.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::swan {
namespace {

// The settings of a case, applied to the prepared state.
using Settings = std::function<void(model::MXnldata&)>;

void no_settings(model::MXnldata& /*x*/) {}

// A case of a routine without arguments, from the state that XNL_INIT
// leaves without depths, Q_INIT having set up depth.
void expect_same(const std::string& name, const test::XnlGrid& g, int iquad, float depth,
                 int iqgrid, const Settings& settings, void (*reference)(),
                 void (*port)(model::Modules&, fortran::Io&)) {
    test::Case c;
    c.setup = [&] {
        model::Modules m = test::prepared(g, iquad, depth, iqgrid);
        settings(m.m_xnldata);
        return m;
    };
    c.reference = reference;
    c.port = port;
    c.open_units = true;
    EXPECT_EQ(test::compare(name, c), "") << name;
}

TEST(QInit, MatchesReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid circle = test::xnl_grid(start, 7, 10, 0.05F, 0.6F);
    const test::XnlGrid sector = test::sector_grid(start, 7, 9, 0.05F, 0.6F, 60.F);
    const auto run = [](model::Modules& m, fortran::Io& io) { q_init(m, io); };
    for (const float depth : {0.7F, 5.F, 300.F}) {
        for (const int iquad : {1, 3}) {
            const std::string where =
                "depth " + std::to_string(depth) + ", IQUAD " + std::to_string(iquad);
            expect_same("circle, " + where, circle, iquad, depth, 3, no_settings,
                        __m_xnldata_MOD_q_init, run);
            expect_same(
                "circle, output, " + where, circle, iquad, depth, 3,
                [](model::MXnldata& x) {
                    x.iq_prt = 2;
                    x.iq_test = 1;
                    x.iq_trf = 1;
                    x.iq_trace = 1;
                },
                __m_xnldata_MOD_q_init, run);
            for (const int iqgrid : {1, 2}) {
                expect_same(
                    "sector, grid " + std::to_string(iqgrid) + ", output, " + where, sector, iquad,
                    depth, iqgrid,
                    [](model::MXnldata& x) {
                        x.iq_prt = 2;
                        x.iq_test = 1;
                    },
                    __m_xnldata_MOD_q_init, run);
            }
        }
    }
}

// Q_MAKEGRID writes the grid to unit LUQ_BQF, which no file is connected
// to, so that each side writes it to fort.77.
TEST(QMakegrid, MatchesReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid circle = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    const test::XnlGrid sector = test::sector_grid(start, 6, 7, 0.05F, 0.5F, 60.F);
    const auto run = [](model::Modules& m, fortran::Io& io) { q_makegrid(m, io); };
    const std::vector<std::pair<std::string, Settings>> settings = {
        {"defaults", no_settings},
        {"output",
         [](model::MXnldata& x) {
             x.iq_prt = 2;
             x.iq_test = 2;
             x.iq_log = 1;
             x.iq_screen = 2;
             x.iq_trace = 1;
         }},
        {"not compacted", [](model::MXnldata& x) { x.iq_compact = 0; }},
        {"no symmetry or filter",
         [](model::MXnldata& x) {
             x.iq_sym = 0;
             x.iq_filt = 0;
         }},
        {"locus 1", [](model::MXnldata& x) { x.iq_locus = 1; }},
        {"locus 3", [](model::MXnldata& x) { x.iq_locus = 3; }},
        {"nearest",
         [](model::MXnldata& x) {
             x.iq_interp = 2;
             x.iq_test = 2;
         }},
        {"Gauss-Legendre",
         [](model::MXnldata& x) {
             x.iq_gauleg = 8;
             x.iq_qrule = 3;
             x.klocus = 8;
         }},
        {"lumping",
         [](model::MXnldata& x) {
             x.iq_lump = 10;
             x.klocus = 10;
         }},
        {"Simpson",
         [](model::MXnldata& x) {
             x.iq_nsimp = 20;
             x.iq_qrule = 2;
         }},
        {"not modified", [](model::MXnldata& x) { x.iq_mod = 0; }},
        {"geometric scaling", [](model::MXnldata& x) { x.iq_geom = 1; }},
    };
    for (const auto& [name, setting] : settings) {
        const Settings with_unit = [&setting](model::MXnldata& x) {
            setting(x);
            x.luq_bqf = 77;
        };
        expect_same(name + ", deep", circle, 1, 0.F, 3, with_unit, __m_xnldata_MOD_q_makegrid, run);
        if (name != "geometric scaling") {
            expect_same(name + ", 3 m", circle, 3, 3.F, 3, with_unit, __m_xnldata_MOD_q_makegrid,
                        run);
        }
    }
    const Settings with_unit = [](model::MXnldata& x) { x.luq_bqf = 77; };
    expect_same("sector, grid 1", sector, 1, 0.F, 1, with_unit, __m_xnldata_MOD_q_makegrid, run);
    expect_same("sector, grid 2", sector, 3, 4.F, 2, with_unit, __m_xnldata_MOD_q_makegrid, run);
}

struct CtrgridCase {
    std::string name{};
    int iquad = 1;
    float depth = 0.F;
    int itask = 2;
    // The depths whose grid files exist, made from the prepared state, and
    // a file then renamed.
    std::vector<float> premade{};
    std::pair<std::string, std::string> rename{};
    Settings settings = no_settings;
};

TEST(QCtrgrid, MatchesReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    const auto output = [](model::MXnldata& x) {
        x.iq_prt = 2;
        x.iq_log = 1;
        x.iq_screen = 3;
    };
    const std::vector<CtrgridCase> cases = {
        {.name = "deep, made"},
        {.name = "deep, made, output", .settings = output},
        {.name = "deep, read", .premade = {0.F}, .settings = output},
        {.name = "deep, checked", .itask = 1, .premade = {0.F}, .settings = output},
        {.name = "deep, checked without file", .itask = 1, .settings = output},
        {.name = "deep, in memory",
         .settings =
             [](model::MXnldata& x) {
                 x.lastquadfile = "quad99999.bqf";
                 x.iq_prt = 1;
                 x.iq_screen = 1;
             }},
        {.name = "deep, always made",
         .premade = {0.F},
         .settings =
             [](model::MXnldata& x) {
                 x.iq_make = 2;
                 x.iq_log = 1;
             }},
        {.name = "deep, only made", .settings = [](model::MXnldata& x) { x.iq_make = 3; }},
        {.name = "3 m, made", .iquad = 3, .depth = 3.F, .settings = output},
        {.name = "3 m, read", .iquad = 3, .depth = 3.03F, .premade = {3.F}, .settings = output},
        {.name = "3 m, file of 2 m",
         .iquad = 3,
         .depth = 3.F,
         .premade = {2.F},
         .rename = {"quad00020.bqf", "quad00030.bqf"},
         .settings = [](model::MXnldata& x) { x.iq_prt = 1; }},
        {.name = "below the depth step", .iquad = 3, .depth = 0.04F},
        {.name = "beyond the maximum depth", .iquad = 3, .depth = 3000.F},
        {.name = "invalid dispersion",
         .settings =
             [](model::MXnldata& x) {
                 x.iq_disp = 3;
                 x.iq_prt = 1;
             }},
    };
    for (const CtrgridCase& cc : cases) {
        int port_igrid = -5;
        int ref_igrid = -5;
        test::Case c;
        c.setup = [&] {
            model::Modules m = test::prepared(g, cc.iquad, cc.depth);
            const model::Modules prepared = m;
            for (const float depth : cc.premade) {
                fortran::Io io;
                m = prepared;
                m.m_xnldata.q_depth = cc.iquad == 3 ? depth : m.m_xnldata.q_maxdepth;
                int igrid = 0;
                q_ctrgrid(m, io, 2, igrid);
            }
            if (!cc.premade.empty()) {
                std::filesystem::remove("xnl4v5.log");
                std::filesystem::remove("xnl4v5.prt");
                if (!cc.rename.first.empty()) {
                    std::filesystem::rename(cc.rename.first, cc.rename.second);
                }
                test::copy_to_sides();
            }
            m = prepared;
            cc.settings(m.m_xnldata);
            return m;
        };
        c.open_units = true;
        c.reference = [&] { __m_xnldata_MOD_q_ctrgrid(&cc.itask, &ref_igrid); };
        c.port = [&](model::Modules& m, fortran::Io& io) {
            q_ctrgrid(m, io, cc.itask, port_igrid);
        };
        c.outputs = [&] {
            return port_igrid == ref_igrid ? std::string()
                                           : "igrid " + std::to_string(port_igrid) + " and " +
                                                 std::to_string(ref_igrid);
        };
        EXPECT_EQ(test::compare(cc.name, c), "") << cc.name;
    }
}

// The nearest grid file of a depth, among the files of 2, 3 and 10 m,
// with its scale factor.
TEST(QSearchgrid, MatchesReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 6, 8, 0.05F, 0.5F);
    for (const float depth : {3.F, 2.5F, 2.96F, 2.1F, 4.F, 6.F, 15.F, 30.F, 1.F, 0.5F}) {
        for (const int iq_prt : {0, 2}) {
            int port_igrid = -5;
            int ref_igrid = -5;
            test::Case c;
            c.setup = [&] {
                model::Modules m = test::prepared(g, 3, 3.F);
                const model::Modules prepared = m;
                for (const float made : {2.F, 3.F, 10.F}) {
                    fortran::Io io;
                    m = prepared;
                    m.m_xnldata.q_depth = made;
                    int igrid = 0;
                    q_ctrgrid(m, io, 2, igrid);
                }
                std::filesystem::remove("xnl4v5.log");
                std::filesystem::remove("xnl4v5.prt");
                test::copy_to_sides();
                m = prepared;
                auto& x = m.m_xnldata;
                x.iq_prt = iq_prt;
                x.iq_screen = iq_prt / 2;
                // The spectrum that XNL_MAIN copies to A, for Q_DSCALE.
                std::mt19937 rng(5402);  // NOLINT(cert-msc32-c,cert-msc51-cpp)
                const std::vector<float> a = test::spectrum(g, 0.1F, 0.5F, 2.F, 0.2F, rng);
                x.a.allocate({g.nsig, g.ndir});
                std::copy(a.begin(), a.end(), x.a.data());
                return m;
            };
            c.open_units = true;
            c.reference = [&] { __m_xnldata_MOD_q_searchgrid(&depth, &ref_igrid); };
            c.port = [&](model::Modules& m, fortran::Io& io) {
                q_searchgrid(m, io, depth, port_igrid);
            };
            c.outputs = [&] {
                return port_igrid == ref_igrid ? std::string()
                                               : "igrid " + std::to_string(port_igrid) + " and " +
                                                     std::to_string(ref_igrid);
            };
            const std::string name =
                "depth " + std::to_string(depth) + ", IQ_PRT " + std::to_string(iq_prt);
            EXPECT_EQ(test::compare(name, c), "") << name;
        }
    }
}

TEST(QNearest, MatchesReference) {
    std::mt19937 rng(5401);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    model::Modules m{};
    differential::store(m);
    fortran::Io io;
    std::vector<float> port;
    std::vector<float> reference;
    for (int sample = 0; sample < 400; ++sample) {
        const float wk = sample % 20 == 0 ? 0.5F : unit(rng);
        const float wa = sample % 30 == 0 ? 0.5F : unit(rng);
        std::array<float, 4> w{(1.F - wk) * (1.F - wa), wk * (1.F - wa), (1.F - wk) * wa, wk * wa};
        if (sample % 50 == 1) {
            w = {0.F, 0.F, 0.F, 0.F};
        }
        int ik = 1 + (sample % 7);
        int ia = 1 + (sample % 11);
        std::array<float, 4> r = w;
        int rik = ik;
        int ria = ia;
        q_nearest(m, io, ik, ia, w[0], w[1], w[2], w[3]);
        __m_xnldata_MOD_q_nearest(&rik, &ria, &r[0], &r[1], &r[2], &r[3]);
        port.insert(port.end(), w.begin(), w.end());
        port.push_back(static_cast<float>(ik));
        port.push_back(static_cast<float>(ia));
        reference.insert(reference.end(), r.begin(), r.end());
        reference.push_back(static_cast<float>(rik));
        reference.push_back(static_cast<float>(ria));
    }
    EXPECT_EQ(differential::mismatches<float>(port, reference), "");
}

}  // namespace
}  // namespace barracuda::swan
