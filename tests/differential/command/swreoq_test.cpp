// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREOQ against the reference, called as SPROUT calls it, command after
// command in one session, on sets of output locations that the session
// starts with: TABLE with each header option, a file name or none, the
// quantities that need computed variables or extra output, partition
// parameters, UNIT and unknown quantities, and the quantities it does not
// allow; BLOCK with each header option,
// Matlab and VTK names, LAYOUT and the set types it does not allow; SPECOUT
// with 1D and 2D, absolute and relative spectra and their options; NESTOUT;
// NetCDF file names and SPECOUT's NetCDF options, which only SWAN built with
// -netcdf reads; PLOT; keywords SWREOQ does not know; a 1D run; a parallel
// run's file
// names; the last output requests SWAN has room for; the times of each
// request in nonstationary and stationary runs, with the PVD files and
// directories of VTK block output; and trace and test output.

#include <gtest/gtest.h>

#include <functional>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

#include "command/swreoq.hpp"
#include "session.hpp"

extern "C" void swreoq_(int* found);

namespace barracuda::swan {
namespace {

using differential::command::command_lines;

model::Opsdat& add_set(model::Modules& m, std::string_view type, std::string_view name) {
    auto& o = m.outp_data;
    if (!o.lops) {
        o.fops.resize(1);
        o.lops = true;
    } else {
        o.fops.emplace_back();
    }
    auto& set = o.fops.back();
    set.pstype = type;
    set.psname = name;
    return set;
}

void set_grid(model::Opsdat& set, int mx, int my, std::initializer_list<float> opr) {
    set.opi(1) = mx;
    set.opi(2) = my;
    int i = 0;
    for (const float value : opr) {
        set.opr(++i) = value;
    }
}

// The sets of output locations of a run on a regular grid: the computational
// grid as a subgrid, a frame, three points and a nest grid.
void sets(model::Modules& m) {
    auto& grid = add_set(m, "H", "COMPGRID");
    set_grid(grid, 21, 11, {1000.F, -250.F, 1000.F, 375.F, 0.5235988F});
    grid.xp.allocate({0});
    grid.yp.allocate({0});
    auto& frame = add_set(m, "F", "frame");
    set_grid(frame, 11, 6, {0.F, 0.F, 500.F, 250.F, 0.F});
    frame.xp.allocate({0});
    frame.yp.allocate({0});
    auto& points = add_set(m, "P", "pts");
    points.mip = 3;
    points.xp.allocate({3});
    points.yp.allocate({3});
    for (int i = 1; i <= 3; ++i) {
        points.xp(i) = 100.F * static_cast<float>(i);
        points.yp(i) = 50.F;
    }
    auto& nest = add_set(m, "N", "nest");
    set_grid(nest, 4, 3, {200.F, 100.F, 300.F, 200.F, 0.F});
    nest.mip = 14;
    nest.xp.allocate({14});
    nest.yp.allocate({14});
}

#ifdef BARRACUDA_NETCDF
using differential::command::Outputs;
using differential::command::Session;

// OQI(4) of the requests other than BLOCK that SWAN built with -netcdf sets
// it for: every SPECOUT, to SPECOUT's NetCDF options, and a nest file in
// NetCDF. The comparison of the module state has it for BLOCK only, and
// leaves it out for the rest, such as TABLE, which never set it.
void add_oqi4(Outputs& out, const model::Modules& m) {
    if (m.outp_data.lorq) {
        for (const model::Orqdat& request : m.outp_data.forq) {
            const std::string_view rtype = request.rqtype.view();
            const std::string_view file = m.outp_data.outp_files(request.oqi(2)).view();
            const bool netcdf = file.find(".nc") != std::string_view::npos ||
                                file.find(".NC") != std::string_view::npos;
            if (rtype == "SPE1" || rtype == "SPEC" || (rtype == "SPRC" && netcdf)) {
                out.add("OQI(4)", request.oqi(4));
            }
        }
    }
}
#endif

class Swreoq : public differential::command::SessionTest {
protected:
    // Reads the commands, one a line, as SPROUT does after SWREPS.
    void expect_reads(std::string input, std::string_view what,
                      std::function<void(model::Modules&)> setup = sets) {
        expect_same(
            command_lines(
                std::move(input), std::move(setup), [](int& found) { swreoq_(&found); },
                [](model::Modules& m, fortran::Io& io, bool& found) { swreoq(m, io, found); }),
            what);
    }
};

TEST_F(Swreoq, Table) {
    expect_reads(
        "TABLE 'pts' HEADER 'tab1.out' HSIGN DEPTH TMBOT\n"
        "TABLE 'pts' NOHEAD 'tab2.out' XP YP DIST UBOT STEEPNESS\n"
        "TAB 'pts' INDEXED 'tab3.out' DISSIP LEAK GENE PROPA REDC DISI\n"
        "TABLE 'pts' SWAN 'tab4.out' WIND SETUP ZLEN TM01 RTP\n"
        "TABLE 'pts' STAB 'tab5.out' PTHSIGN PTRTP\n"
        "TABLE 'pts' FILE 'tab6.out' HS\n"
        "TABLE 'pts' PAPER\n"
        "TABLE 'pts' HEAD\n"
        "table 'pts' head 'lower' hs dep\n"
        "TABLE 'COMPGRID' NOHEAD 'grid.tab' HS\n"
        "TABLE 'frame' NOHEAD 'frame.tab' HS\n"
        "TABLE 'nest' NOHEAD 'nest.tab' HS\n",
        "TABLE with each header option and quantities");
    expect_reads(
        "TABLE 'pts' NOHEAD 'unit' HS UNIT DEP PTWLEN UNIT=2. TM02\n"
        "TABLE 'pts' NOHEAD 'unknown' QQQQ HS\n"
        "TABLE 'pts' NOHEAD 'parts' PARTITIONS NPART PTDIR PTDSPR PTWFRAC PTSTEEPNESS\n"
        "TABLE 'pts' NOHEAD 'special' PPER RPER DTM FWID AAAA\n"
        "TABLE 'none' NOHEAD 'x' HS\n",
        "TABLE with UNIT, unknown quantities, partitions and an unknown set");
}

TEST_F(Swreoq, NotAllowed) {
    expect_reads(
        "TABLE 'pts' NOHEAD 'na' EEEE HS PT02HS PT10HS PT03RTP PT04WLEN PT05DIR DEP\n"
        "TABLE 'pts' HEAD 'nb' PT06DSPR PT07WFRAC PT09STEE PT10STEE PTSTEE\n",
        "quantities TABLE does not allow, and partitions asked by their number");
}

TEST_F(Swreoq, ComputedVariables) {
    expect_reads(
        "TABLE 'pts' NOHEAD 'c1' TMBOT DISB DISSU DISW DISV GENE GENW REDI REDQ REDT\n"
        "TABLE 'pts' NOHEAD 'c2' PROPA PROPX PROPT PROPS RADS DISTU DISM DISSW DISI REDB REDC\n"
        "TABLE 'pts' NOHEAD 'c3' TMBOT GENE REDC ZLEN\n",
        "TABLE with every computed variable, twice");
    expect_reads("TABLE 'pts' NOHEAD 'late' REDC GENE\n", "computed variables in another order");
    expect_reads("TABLE 'pts' NOHEAD 'gene' GENE\n",
                 "GENE alone, the first of the quantities from 60 up that are extra output");
}

TEST_F(Swreoq, Block) {
    expect_reads(
        "BLOCK 'COMPGRID' NOHEAD 'blk.mat'\n"
        "BLOCK 'COMPGRID' HEADER 'blk.txt'\n"
        "BLOCK 'COMPGRID' HEADER 'blk.mat'\n"
        "BLOCK 'COMPGRID' HEAD 'blk.MAT'\n"
        "BLOCK 'COMPGRID' NOHEAD 'blk.vtk'\n"
        "BLOCK 'COMPGRID' HEAD 'out.VTK'\n"
        "BLOCK 'COMPGRID' HEAD\n"
        "BLOCK 'COMPGRID' PAPER\n"
        "BLOCK 'COMPGRID' FILE 'long' LONG\n"
        "BLO 'frame' NOHEAD 'frame.blk'\n"
        "block 'compgrid' nohead 'lower'\n",
        "BLOCK with each header option and file name");
    expect_reads(
        "BLOCK 'COMPGRID' NOHEAD 'lay3' LAY 3 ZZZZ\n"
        "BLOCK 'COMPGRID' NOHEAD 'lay4' LAYOUT 4 ZZZZ\n"
        "BLOCK 'COMPGRID' NOHEAD 'lay1' LAY IDLA=1 ZZZZ\n"
        "BLOCK 'COMPGRID' NOHEAD 'lay2' LAY 2 ZZZZ\n"
        "BLOCK 'COMPGRID' NOHEAD 'lay5' LAY 5 ZZZZ\n"
        "BLOCK 'COMPGRID' NOHEAD 'layend' LAY 3\n"
        "BLOCK 'COMPGRID' NOHEAD 'nolay' LAY\n",
        "BLOCK with LAYOUT");
    expect_reads(
        "BLOCK 'pts' NOHEAD 'points'\n"
        "BLOCK 'nest' NOHEAD 'nest'\n"
        "BLOCK 'none' NOHEAD 'none'\n"
        "BLOCK 'COMPGRID'\n"
        "BLOCK 'COMPGRID' NOHEAD\n",
        "BLOCK on sets it does not allow, and missing data");
}

TEST_F(Swreoq, NetcdfNames) {
    std::string input =
        "SPEC 'pts' SPEC2D 'sp.nc' MON ESCA COMP MDGRID NOAUX\n"
        "SPEC 'pts' 'sp2' ESCA NOAUX\n"
        "SPEC 'pts' SPEC1D REL 'sp3.NC' MONTH\n"
        "SPEC 'pts' 'sp4' NOAUX MON\n"
        "NEST 'nest' 'nest.nc'\n"
        "TABLE 'pts' NOHEAD 'tab.nc' XP YP TIME\n"
        "TABLE 'pts' HEAD 'tab2.NC'\n"
        "BLOCK 'COMPGRID' NOHEAD 'blk.nc' XP YP\n";
#ifdef BARRACUDA_NETCDF
    Session session = command_lines(
        std::move(input), sets, [](int& found) { swreoq_(&found); },
        [](model::Modules& m, fortran::Io& io, bool& found) { swreoq(m, io, found); });
    session.swan = [swan = std::move(session.swan)](Outputs& out) {
        swan(out);
        add_oqi4(out, differential::command::reference_state());
    };
    session.port = [port = std::move(session.port)](model::Modules& m, fortran::Io& io,
                                                    Outputs& out) {
        port(m, io, out);
        add_oqi4(out, m);
    };
    expect_same(session, "NetCDF file names and SPECOUT's NetCDF options");
#else
    expect_reads(std::move(input),
                 "NetCDF file names, and SPECOUT's NetCDF options, which this SWAN doesn't know");
#endif
}

TEST_F(Swreoq, Spec) {
    expect_reads(
        "SPEC 'pts' SPEC1D 'sp1'\n"
        "SPEC 'pts' SPEC2D 'sp2'\n"
        "SPECOUT 'pts' 'sp3'\n"
        "SPEC 'pts' FS1D REL 'sp4'\n"
        "SPEC 'pts' SFD ABS 'sp5'\n"
        "SPEC 'pts' REL L 'sp6'\n"
        "SPEC 'pts' L 'sp7'\n"
        "SPEC 'pts' SPEC1D ABS S 'sp8'\n"
        "SPEC 'pts' SPEC1D L 'sp9'\n"
        "SPEC 'pts' SPEC1D REL L 'sp10'\n"
        "spec 'pts' spec1d rel 'lower'\n"
        "SPEC 'COMPGRID' 'grid.sp'\n"
        "SPEC 'nest' SPEC2D REL 'nest.sp'\n",
        "SPECOUT with each option");
    expect_reads(
        "SPEC 'pts'\n"
        "SPEC 'none' 'none.sp'\n",
        "SPECOUT without a file name or with an unknown set");
}

TEST_F(Swreoq, Nest) {
    expect_reads(
        "NESTOUT 'nest' 'nest.out'\n"
        "NEST 'nest' 'n2'\n"
        "NEST 'pts' 'n3'\n"
        "NEST 'COMPGRID' 'n4'\n"
        "NEST 'none' 'n5'\n"
        "NEST 'nest'\n",
        "NESTOUT, on sets it does not allow and without a file name");
}

TEST_F(Swreoq, Unknown) {
    expect_reads(
        "PLOT 'COMPGRID' 'x'\n"
        "PLO\n"
        "QQQ 'x'\n"
        "BL 'COMPGRID' NOHEAD 'x'\n"
        "TA 'pts' NOHEAD 'x'\n"
        "SPE 'pts' 'x'\n"
        "NES 'nest' 'x'\n"
        "GROUP 'g' 0 1 0 1\n",
        "PLOT and keywords SWREOQ does not know");
}

TEST_F(Swreoq, OneD) {
    expect_reads(
        "BLOCK 'COMPGRID' NOHEAD 'b'\n"
        "NESTOUT 'nest' 'n'\n"
        "TABLE 'pts' NOHEAD 't' HS\n"
        "SPEC 'pts' 's'\n",
        "commands a 1D run does not allow", [](model::Modules& m) {
            sets(m);
            m.swcomm3.oned = true;
        });
}

TEST_F(Swreoq, Parallel) {
    expect_reads(
        "TABLE 'pts' NOHEAD 'tab.out' HS\n"
        "TABLE 'pts' HEAD\n"
        "SPEC 'pts' 'sp'\n"
        "NEST 'nest' 'nest name'\n"
        "BLOCK 'COMPGRID' NOHEAD 'b.mat'\n"
        "BLOCK 'COMPGRID' NOHEAD 'b.vtk'\n"
        "BLOCK 'COMPGRID' HEAD\n",
        "file names in a parallel run", [](model::Modules& m) {
            sets(m);
            m.m_parall.parll = true;
            m.m_parall.inode = 7;
            m.m_parall.nproc = 8;
        });
    expect_reads("TABLE 'pts' NOHEAD 'big' HS\n", "a node number of four digits",
                 [](model::Modules& m) {
                     sets(m);
                     m.m_parall.parll = true;
                     m.m_parall.inode = 1234;
                 });
}

TEST_F(Swreoq, LastRequests) {
    expect_reads(
        "TABLE 'pts' NOHEAD 't249' HS\n"
        "SPEC 'pts' 's250'\n",
        "requests 249 and 250", [](model::Modules& m) {
            sets(m);
            m.outp_data.nreoq = 248;
        });
}

TEST_F(Swreoq, OutputTimes) {
    const auto nonstationary = [](model::Modules& m) {
        sets(m);
        m.swcomm3.nstatm = 1;
    };
    expect_reads(
        "TABLE 'pts' NOHEAD 't1' HS OUTPUT 20260101.000000 3600. SEC\n"
        "TABLE 'pts' HEAD 't2' HS DEP OUT 20260101.120000 1.5 HR\n"
        "BLOCK 'COMPGRID' NOHEAD 'b1' HS OUTPUT 20260102.000000 30 MIN\n"
        "SPEC 'pts' SPEC1D 's1' OUTPUT 20260101.000000 1 DAY\n"
        "NEST 'nest' 'n1' OUT 20251231.230000 600\n"
        "TABLE 'pts' NOHEAD 't3' HS OUTPUT TBEG=20260103.000000 DELT=2. HR\n",
        "the times of each request", nonstationary);
    expect_reads(
        "TABLE 'pts' NOHEAD 't' HS OUTPUT 20260101.000000 3600. SEC\n"
        "SPEC 'pts' 's' OUTPUT 20260101.000000 1. HR\n"
        "NEST 'nest' 'n' OUTPUT 20260101.000000 1. HR\n"
        "BLOCK 'COMPGRID' NOHEAD 'b' HS OUTPUT 20260101.000000 1. HR\n",
        "times in a stationary run");
    expect_reads(
        "TABLE 'pts' NOHEAD 't' HS OUTPUT\n"
        "SPEC 'pts' 's' OUTPUT 20260101.000000\n",
        "times missing", nonstationary);
    expect_reads("TABLE 'pts' NOHEAD 't' HS OUTPUT 01/02/26.03:04:05 1. HR\n",
                 "another time coding", [](model::Modules& m) {
                     sets(m);
                     m.swcomm3.nstatm = 1;
                     m.ocpcomm4.itmopt = 3;
                 });
    const auto vtk = [](model::Modules& m) {
        sets(m);
        m.swcomm3.nstatm = 1;
        m.m_parall.iammaster = true;
    };
    expect_reads(
        "BLOCK 'COMPGRID' NOHEAD 'out.vtk' HS OUTPUT 20260101.000000 1. HR\n"
        "BLOCK 'COMPGRID' NOHEAD 'second.vtk' DEP OUTPUT 20260101.000000 1. HR\n",
        "VTK block output with times", vtk);
    expect_reads("BLOCK 'COMPGRID' NOHEAD 'upper.VTK' HS OUTPUT 20260101.000000 1. HR\n",
                 "VTK block output with times, in upper case", vtk);
    expect_reads("BLOCK 'COMPGRID' NOHEAD 'node.vtk' HS OUTPUT 20260101.000000 1. HR\n",
                 "VTK output of a parallel run", [](model::Modules& m) {
                     sets(m);
                     m.swcomm3.nstatm = 1;
                     m.m_parall.iammaster = true;
                     m.m_parall.parll = true;
                     m.m_parall.inode = 1;
                     m.m_parall.nproc = 3;
                 });
    expect_reads("BLOCK 'COMPGRID' NOHEAD 'out.vtk' HS OUTPUT 20260101.000000 1. HR\n",
                 "VTK output of a node other than the master", nonstationary);
}

TEST_F(Swreoq, TraceAndTest) {
    expect_reads(
        "TABLE 'pts' NOHEAD 'traced' HS DEP\n"
        "SPEC 'pts' 'sp'\n"
        "QQQ\n",
        "with trace and test output", [](model::Modules& m) {
            sets(m);
            m.ocpcomm4.itrace = 4;
            m.ocpcomm4.ltrace = true;
            m.ocpcomm4.itest = 100;
        });
}

}  // namespace
}  // namespace barracuda::swan
