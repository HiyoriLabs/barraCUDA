// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// XNL_INIT and XNL_MAIN (mod_xnl4v5.f90) against the reference, with
// everything they call: deep water, deep water with the WAM depth scaling
// and finite depth; the interaction grids made, read again, made anew for
// a file that does not fit, and searched for; dry points; full circles and
// sectors; the errors of the input and of the settings; and the settings
// and test output that only the file xnl4v5.cfg selects. Each case
// compares the transfer rates, the error codes, the module state and every
// file the two sides leave, standard output included.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/xnl_run.hpp"
#include "physics/xnl_test.hpp"
#include "support/compare.hpp"

namespace barracuda::swan {
namespace {

using differential::mismatches;
using test::expect_same;
using test::XnlRun;

TEST(XnlMain, DeepWaterMatchesReference) {
    const std::vector<XnlRun> runs = {
        {.name = "deep", .iquad = 1, .depths = {20.F, 3.F}, .calls = {20.F, 3.F, 40.F}},
        {.name = "deep scaled", .iquad = 2, .depths = {5.F, 20.F}, .calls = {3.F, 30.F, 0.8F}},
        {.name = "deep, debug output",
         .iquad = 1,
         .cfg = "PRINT 2\nLOGGING 1\nTEST 1\nTRACE 1\nSCREEN 3\n",
         .nsig = 6,
         .ndir = 8,
         .iproc = -1,
         .calls = {20.F}},
        {.name = "deep scaled, test output",
         .iquad = 2,
         .cfg = "TEST 2\nINTEG 2\nT13 1\nTRANSF 1\nLOGGING 1\n",
         .nsig = 6,
         .ndir = 8,
         .calls = {4.F}},
        {.name = "deep, read again", .iquad = 1, .premade = {.nsig = 8, .ndir = 12}},
        {.name = "deep, file of another grid", .iquad = 1, .premade = {.nsig = 7, .ndir = 12}},
        {.name = "deep, file of other frequencies",
         .iquad = 1,
         .cfg = "PRINT 1\n",
         .premade = {.nsig = 8, .ndir = 12, .fhigh = 0.6F}},
        {.name = "deep scaled, printed", .iquad = 2, .cfg = "PRINT 1\n", .calls = {3.F}},
        {.name = "deep, file of another grid, printed",
         .iquad = 1,
         .cfg = "PRINT 2\n",
         .premade = {.nsig = 7, .ndir = 12}},
        {.name = "deep, test data cut off",
         .iquad = 1,
         .cfg = "LOGGING 1\n",
         .premade = {.nsig = 8, .ndir = 12},
         .edit = [] { test::cut_before_record("quad99999.bqf", test::kJacRecord); }},
        {.name = "deep, file of other directions",
         .iquad = 1,
         .sector = 60.F,
         .iqgrid = 1,
         .premade = {.nsig = 8, .ndir = 12, .sector = 70.F, .iqgrid = 1}},
    };
    for (const XnlRun& run : runs) {
        expect_same(run);
    }
}

TEST(XnlMain, FiniteDepthMatchesReference) {
    const std::vector<XnlRun> runs = {
        {.name = "finite depth",
         .iquad = 3,
         .depths = {2.F, 7.5F, 7.52F, 30.F},
         .calls = {7.5F, 2.F, 12.F, 30.F, 7.53F}},
        {.name = "dry points",
         .iquad = 3,
         .files = {{"xnl5_errors.txt", test::kXnlErrors}},
         .depths = {0.01F, 3.F, -1.F},
         .calls = {0.01F, 3.F}},
        {.name = "finite depth, read again",
         .iquad = 3,
         .depths = {2.F, 6.F},
         .calls = {6.F, 2.F},
         .premade = {.nsig = 8, .ndir = 12}},
        {.name = "finite depth, file of another depth",
         .iquad = 3,
         .cfg = "PRINT 1\nLOGGING 1\n",
         .depths = {3.F},
         .calls = {3.F},
         .premade = {.nsig = 8, .ndir = 12, .depths = {2.F}},
         .edit = [] { test::rename_file("quad00020.bqf", "quad00030.bqf"); }},
        {.name = "finite depth, debug output",
         .iquad = 3,
         .cfg = "PRINT 2\nLOGGING 1\nTEST 2\nTRACE 1\nSCREEN 3\nINTEG 2\nT13 1\nTRANSF 2\n"
                "COMPACT 0\n",
         .nsig = 6,
         .ndir = 8,
         .depths = {3.F},
         .calls = {3.F, 5.F}},
        {.name = "finite depth, test data cut off",
         .iquad = 3,
         .depths = {6.F},
         .calls = {2.F, 6.F},
         .premade = {.nsig = 8, .ndir = 12, .depths = {2.F, 6.F}},
         .edit = [] { test::cut_before_record("quad00020.bqf", test::kJacRecord); }},
        {.name = "search without grids",
         .iquad = 3,
         .cfg = "SEARCH 1\n",
         .depths = {},
         .calls = {5.F}},
        {.name = "search",
         .iquad = 3,
         .cfg = "SEARCH 1\nPRINT 2\nSCREEN 1\n",
         .depths = {3.F, 10.F},
         .calls = {3.04F, 6.F, 25.F, 1.5F}},
    };
    for (const XnlRun& run : runs) {
        expect_same(run);
    }
}

// Every setting of xnl4v5.cfg that changes the computation.
TEST(XnlMain, SettingsMatchReference) {
    const std::vector<std::pair<std::string, std::string>> settings = {
        {"nearest", "INTERP 2\n"},
        {"no symmetry, filter or tail", "SYM 0\nFILT 0\nTAIL 0\n"},
        {"locus 1", "LOCUS 1\n"},
        {"locus 3", "LOCUS 3\n"},
        {"Gauss-Legendre", "GAULEG 10\n"},
        {"lumping", "LUMPING 12\n"},
        {"Simpson", "NSIMP 20\n"},
        {"not modified", "MODIFY 0\n"},
        {"always made", "MAKE 2\n"},
        {"only made", "MAKE 3\n"},
        {"not compacted", "COMPACT 0\nTRANSF 3\n"},
        {"geometric scaling", "GEOM 1\nPRINT 1\nSCREEN 1\n"},
        {"filters",
         "NLOCUS 20\nSECTOR 90\nF_KRAT 3\nF_DMAX 60\nF_FRAC 0.05\nFF_TAIL 0.8\n"
         "dstep 0.5\n"},
        {"test ranges", "MTEST 2 4 1 3\nPRINT 1\nXDIA 1\n"},
        {"transformation and integration output",
         "MTEST 1 3 1 3\nTRANSF 3\nCOMPACT 0\nINTEG 2\nINTERP 2\n"},
        {"compacted transformation output", "MTEST 2 4 2 5\nTRANSF 2\n"},
    };
    for (const auto& [name, cfg] : settings) {
        for (const int iquad : {1, 3}) {
            expect_same({.name = name + ", IQUAD " + std::to_string(iquad),
                         .iquad = iquad,
                         .cfg = cfg,
                         .nsig = 7,
                         .ndir = 10,
                         .depths = {4.F},
                         .calls = {4.F}});
        }
    }
}

TEST(XnlMain, SectorsMatchReference) {
    const std::vector<XnlRun> runs = {
        {.name = "sector, grid 1", .iquad = 1, .sector = 60.F, .iqgrid = 1},
        {.name = "sector, grid 2",
         .iquad = 3,
         .sector = 80.F,
         .iqgrid = 2,
         .depths = {6.F},
         .calls = {6.F}},
        {.name = "full circle, grid 1", .iquad = 1, .iqgrid = 1},
        {.name = "sector, grid 3", .iquad = 1, .sector = 60.F},
        {.name = "asymmetric sector", .iquad = 1, .sector = 60.F, .turn = 10.F, .iqgrid = 2},
    };
    for (const XnlRun& run : runs) {
        expect_same(run);
    }
}

TEST(XnlMain, ErrorsMatchReference) {
    const std::vector<XnlRun> runs = {
        {.name = "IQUAD 4", .iquad = 4},
        {.name = "IQUAD 0", .iquad = 0},
        {.name = "IQGRID 0", .iquad = 1, .iqgrid = 0},
        {.name = "IQGRID 4", .iquad = 1, .iqgrid = 4},
        {.name = "tail", .iquad = 1, .pftail = -0.5F},
        {.name = "settings",
         .iquad = 3,
         .cfg = "COUPLING 5\nCOMPACT 2\nFILT 3\nGAULEG -1\nGEOM 2\nINTERP 3\nDSCALE 2\n"
                "NSIMP 5\nDISPER 3\nGRID 4\n",
         .files = {{"xnl5_errors.txt", test::kXnlErrors}}},
        {.name = "lumping with Gauss-Legendre", .iquad = 1, .cfg = "LUMPING 5\nGAULEG 5\n"},
        {.name = "odd Simpson", .iquad = 1, .cfg = "NSIMP 21\n"},
    };
    for (const XnlRun& run : runs) {
        expect_same(run);
    }
}

// More than ten warnings stop the program: here eleven dry points.
TEST(XnlMain, TooManyWarningsStopLikeReference) {
    test::expect_same_stop("dry points", std::vector<float>(12, 0.01F), "", "Too many warnings");
}

// Simpson's rule with more points than Gauss-Legendre integration leaves on
// a locus stops the program in Q_MODIFY.
TEST(XnlMain, SimpsonBeyondTheLocusStopsLikeReference) {
    test::expect_same_stop("Simpson", {4.F}, "GAULEG 6\nNSIMP 20\n", "Q_MODIFY: iq_nsimp");
}

// Q_ADDTAIL, Q_DSCALE and Q_CHKCONS on their own, from the state of
// XNL_INIT on a grid of 7 frequencies and 10 directions.
struct Direct {
    std::string name{};
    float depth = 3.F;
    float ff_tail = 0.75F;
    float pf_tail = -4.F;
    int iq_test = 0;
    // Whether the spectrum is zero.
    bool zero = false;
};

TEST(XnlParts, MatchReference) {
    model::Modules start{};
    test::set_constants(start);
    const test::XnlGrid g = test::xnl_grid(start, 7, 10, 0.05F, 0.5F);
    const std::vector<Direct> cases = {
        {.name = "defaults"},
        {.name = "deep, test output", .depth = 500.F, .iq_test = 2},
        {.name = "early tail", .depth = 30.F, .ff_tail = 0.5F, .pf_tail = -5.F},
        {.name = "late tail", .depth = 0.8F, .ff_tail = 0.95F, .iq_test = 1},
        {.name = "no energy", .zero = true},
    };
    for (const Direct& d : cases) {
        std::mt19937 rng(5304);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
        std::vector<float> n = test::spectrum(g, 0.1F, 1.F, 3.F, 0.3F, rng);
        if (d.zero) {
            std::fill(n.begin(), n.end(), 0.F);
        }
        std::uniform_real_distribution<float> unit(-1.F, 1.F);
        std::vector<float> xnl(n.size());
        std::vector<float> diag(n.size());
        for (std::size_t i = 0; i < n.size(); ++i) {
            xnl[i] = 1.e-3F * unit(rng);
            diag[i] = 1.e-2F * unit(rng);
        }
        // Each side's xnl, diag, q_dfac and the four sums.
        std::vector<float> port;
        std::vector<float> reference;
        test::Case c;
        c.open_units = true;
        c.setup = [&] {
            model::Modules m = test::prepared(g, 3, d.depth);
            m.m_xnldata.ff_tail = d.ff_tail;
            m.m_xnldata.iq_test = d.iq_test;
            return m;
        };
        c.reference = [&] {
            std::vector<float> x = xnl;
            std::vector<float> dg = diag;
            std::array<float, 5> out{};
            __m_xnldata_MOD_q_addtail(x.data(), dg.data(), &g.nsig, &g.ndir, &d.pf_tail);
            __m_xnldata_MOD_q_dscale(n.data(), g.sigma.data(), g.angle.data(), &g.nsig, &g.ndir,
                                     &d.depth, &start.swcomm3.grav, &out[0]);
            __m_xnldata_MOD_q_chkcons(x.data(), &g.nsig, &g.ndir, &out[1], &out[2], &out[3],
                                      &out[4]);
            reference = x;
            reference.insert(reference.end(), dg.begin(), dg.end());
            reference.insert(reference.end(), out.begin(), out.end());
        };
        c.port = [&](model::Modules& m, fortran::Io& io) {
            std::vector<float> x = xnl;
            std::vector<float> dg = diag;
            std::array<float, 5> out{};
            q_addtail(m, io, x.data(), dg.data(), g.nsig, g.ndir, d.pf_tail);
            q_dscale(m, io, n.data(), g.sigma.data(), g.angle.data(), g.nsig, g.ndir, d.depth,
                     start.swcomm3.grav, out[0]);
            q_chkcons(m, io, x.data(), g.nsig, g.ndir, out[1], out[2], out[3], out[4]);
            port = x;
            port.insert(port.end(), dg.begin(), dg.end());
            port.insert(port.end(), out.begin(), out.end());
        };
        c.outputs = [&] { return mismatches<float>(port, reference); };
        EXPECT_EQ(test::compare(d.name, c), "") << d.name;
    }
}

}  // namespace
}  // namespace barracuda::swan
