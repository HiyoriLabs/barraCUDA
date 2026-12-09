// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets (mod_xnl4v5.f90, serv_xnl4v5.f90 and m_fileio.f90)
// on the lines that SWAN reaches without a file xnl4v5.cfg and that the
// routine tests leave: grid files that an earlier run left, cut short, of
// another grid or of other frequencies; frequencies below zero; and the
// grids whose making traces odd loci or fails. Each run calls XNL_INIT as
// SWCOMP does, with IXGRID 3 and INODE 1, and XNL_MAIN as SWINTFXNL does,
// with XNL and DIAG zero, whatever XNL_INIT returned, since SWAN ignores its
// error code. No run writes xnl4v5.cfg, so every setting keeps its default.
// Each run compares the transfer rates, the error codes, the module state
// and every file the two sides leave, standard output included.

#include <gtest/gtest.h>

#include "physics/xnl_run.hpp"

namespace barracuda::swan {
namespace {

using test::XnlRun;

// A run as SWAN makes one.
void expect_as_swan(XnlRun run) {
    ASSERT_TRUE(run.cfg.empty()) << run.name;
    ASSERT_EQ(run.iqgrid, 3) << run.name;
    ASSERT_EQ(run.iproc, 1) << run.name;
    ASSERT_TRUE(run.iquad >= 1 && run.iquad <= 3) << run.name;
    run.swan = true;
    test::expect_same(run);
}

// A grid file that an earlier run left cut short before its test data:
// XNL_INIT stops at it. XNL_INIT alone, since the failed read leaves the
// file connected at its end: the next read at its depth finds no header,
// deletes the file, and closes the unit that Z_FILEIO then leaves, -1,
// which is gfortran's own internal unit; the reference crashes there
// (Q_CTRGRID 2462-2469, 2559).
TEST(XnlConfig, FindsAGridFileCutShort) {
    expect_as_swan({.name = "cut short",
                    .iquad = 3,
                    .depths = {2.F},
                    .calls = {},
                    .premade = {.nsig = 8, .ndir = 12},
                    .edit = [] { test::cut_before_record("quad00020.bqf", test::kJacRecord); }});
}

// The grid files of an earlier run on another grid, or on other frequencies
// of the same number, which XNL_INIT makes anew.
TEST(XnlConfig, FindsAGridFileOfAnotherGrid) {
    expect_as_swan({.name = "another grid", .iquad = 1, .premade = {.nsig = 7, .ndir = 12}});
}

TEST(XnlConfig, FindsAGridFileOfOtherFrequencies) {
    expect_as_swan({.name = "other frequencies",
                    .iquad = 1,
                    .premade = {.nsig = 8, .ndir = 12, .fhigh = 0.6F}});
}

// CGRID's FLOW -0.05 and FHIGH -0.5, which Q_CHKCONFIG rejects; XNL_INIT
// then returns before Q_ALLOCATE, so the run has no wet point, at which
// XNL_MAIN would write Q_INIT's unallocated arrays.
TEST(XnlConfig, RejectsFrequenciesBelowZero) {
    expect_as_swan({.name = "frequencies below zero",
                    .iquad = 3,
                    .nsig = 6,
                    .ndir = 8,
                    .flow = -0.05F,
                    .fhigh = -0.5F,
                    .depths = {0.01F, -1.F},
                    .calls = {}});
}

// A band of two decades, whose loci for the widest pairs of frequencies are
// wider than long, and whose steps along a locus stop short of its end.
TEST(XnlConfig, TracesLociOfABroadBand) {
    expect_as_swan(
        {.name = "broad band", .iquad = 1, .nsig = 12, .ndir = 12, .flow = 0.01F, .fhigh = 2.F});
}

// Bands of a few per mille, which CGRID accepts, whose loci are long and
// thin: XNL_INIT alone, as SWCOMP calls it, since with FHIGH/FLOW below 4/3
// an XNL_MAIN whose grid succeeded would read Q_ADDTAIL's unset ISIG_TAIL.
// At finite depth Q_LOCPOS finds no end of a locus in 20 doublings.
TEST(XnlConfig, FindsNoEndOfLociOnANarrowBand) {
    expect_as_swan({.name = "narrow band",
                    .iquad = 3,
                    .nsig = 5,
                    .ndir = 8,
                    .flow = 1.F,
                    .fhigh = 1.002F,
                    .depths = {30.F},
                    .calls = {}});
}

// In deep water the width of a locus comes out zero, and its area check
// fails.
TEST(XnlConfig, FindsNoWidthOfLociOnANarrowerBand) {
    expect_as_swan({.name = "narrower band",
                    .iquad = 1,
                    .nsig = 5,
                    .ndir = 8,
                    .flow = 1.F,
                    .fhigh = 1.0008F,
                    .calls = {}});
}

// Frequencies in the kilohertz, which CGRID accepts. On one ring of wave
// numbers, rounding can leave k3's frequency EPS_Q below k1's, so at finite
// depth Q_LOCPOS seeks the ends of a locus for q > 0, and finds no start in
// 20 doublings. Each XNL_MAIN fails the same way, and the next COMPUTE's
// XNL_INIT stops at the error the last one left.
TEST(XnlConfig, FindsNoStartOfLociAtKilohertzFrequencies) {
    expect_as_swan({.name = "kilohertz, two COMPUTEs",
                    .iquad = 3,
                    .nsig = 3,
                    .ndir = 8,
                    .flow = 2113.7F,
                    .fhigh = 4227.4F,
                    .depths = {30.F},
                    .calls = {30.F},
                    .computes = 2});
}

}  // namespace
}  // namespace barracuda::swan
