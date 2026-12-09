// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWREAD against the reference, called as SWMAIN calls it, once or until
// STOP, from the state SWINIT leaves. Each session reads a command file
// whole and compares COMPUT, the module state, PRINT and every file written:
// the study's commands; every other command with its options, defaults,
// abbreviations and errors; INCLUDE files; the end of the file; and trace
// and test output; and the synthetic corpus's command files whole, with
// their data. The unstructured grid waits for its routines. The sessions
// stay off READINP before CGRID, where SWAN reads arrays that CGRID
// allocates, and off the values SWAN leaves undefined:
// MXC, MYC, NREG, IDLA, HSS and TSS left out of the first command that reads
// them, TMP, TMPFT and TMPV freed before their first allocation, XP and YP
// of an inactive test point, XYTST copied past its end, BOTSPC's values
// that a failed read leaves, and the vector heading lines of a READINP that
// names the file the one before it read.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "command/swread.hpp"
#include "fortran/character.hpp"
#include "session.hpp"
#include "support/corpus.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swread_(char* comput, std::size_t comput_len);

extern "C" void swread_scrub();

namespace barracuda::swan {
namespace {

using differential::command::Outputs;
using differential::command::Session;

class Swread : public differential::command::SessionTest {
protected:
    // SWREAD calls times in a row, as SWMAIN calls it after each COMPUTE,
    // with the files given in the working directory.
    void expect_reads(
        std::string input, std::string_view what,
        std::function<void(model::Modules&)> setup = [](model::Modules&) {},
        std::map<std::string, std::string> files = {}, int calls = 1) {
        Session session;
        session.input = std::move(input);
        session.files = std::move(files);
        session.setup = std::move(setup);
        session.swan = [calls](Outputs& out) {
            for (int call = 0; call < calls; ++call) {
                fortran::Character<4> comput = "????";
                swread_(comput.data(), fortran::Character<4>::len());
                out.add("COMPUT", comput);
            }
            swread_scrub();
        };
        session.port = [calls](model::Modules& m, fortran::Io& io, Outputs& out) {
            for (int call = 0; call < calls; ++call) {
                fortran::Character<4> comput = "????";
                swread(m, io, comput.span());
                out.add("COMPUT", comput);
            }
        };
        expect_same(session, what);
    }

    // Reads the commands, then STOP.
    void expect_reads_commands(
        std::string commands, std::string_view what,
        std::function<void(model::Modules&)> setup = [](model::Modules&) {}) {
        expect_reads(std::move(commands) + "STOP\n", what, std::move(setup));
    }
};

// The commands of the study's outer grid with wind, which the tree can read:
// READINP, BOUNDSPEC and BOUNDNEST1 wait for SREDEP and SWBOUN.
constexpr std::string_view kOuterWind =
    "PROJECT 'BCU' 'OUTR'\n"
    "SET LEVEL 0.500 NAUTICAL\n"
    "MODE STATIONARY TWODIMENSIONAL\n"
    "COORDINATES CARTESIAN\n"
    "CGRID REGULAR 5000.00 8000.00 -100.5223 5000.0 3000.0 20 12 CIRCLE 36 0.035 1.0 34\n"
    "INPGRID BOTTOM REGULAR 5000.00 8000.00 -100.5223 20 12 250.0 250.0 EXCEPTION -999.0\n"
    "WIND 8.00 75.00\n"
    "GEN3 WESTH\n"
    "BREAKING\n"
    "FRICTION JONSWAP CONSTANT 0.067\n"
    "TRIAD\n"
    "NGRID 'inner' 4971.87 6479.57 -100.5223 1500.0 1200.0 30 24\n"
    "NESTOUT 'inner' 'inner.nst'\n"
    "POINTS 'OP' 5129.86 5687.40 &\n"
    "5424.82 5632.61 &\n"
    "5719.77 5577.83 &\n"
    "5506.99 6075.04 &\n"
    "5342.64 5190.18\n"
    "TABLE 'OP' NOHEAD 'OP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH\n"
    "SPEC 'OP' SPEC2D 'OP.sp2'\n"
    "COMPUTE\n"
    "STOP\n";

// The transect's, in one dimension.
constexpr std::string_view kTransect =
    "PROJECT 'BCU' 'XSHR'\n"
    "SET LEVEL 0.500 NAUTICAL\n"
    "MODE STATIONARY ONEDIMENSIONAL\n"
    "COORDINATES CARTESIAN\n"
    "CGRID REGULAR 0.00 0.00 0.0000 800.0 0.0 80 0 CIRCLE 36 0.035 1.0 34\n"
    "INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 80 0 10.0 0.0 EXCEPTION -999.0\n"
    "GEN3 WESTH\n"
    "OFF QUAD\n"
    "BREAKING\n"
    "FRICTION JONSWAP\n"
    "TRIAD\n"
    "POINTS 'TP' 0.00 0.00 &\n"
    "100.00 0.00 &\n"
    "200.00 0.00 &\n"
    "300.00 0.00 &\n"
    "400.00 0.00 &\n"
    "500.00 0.00 &\n"
    "600.00 0.00 &\n"
    "700.00 0.00\n"
    "TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH\n"
    "COMPUTE\n"
    "STOP\n";

// The inner grid's, nested in the outer one.
constexpr std::string_view kInner =
    "PROJECT 'BCU' 'INNR'\n"
    "SET LEVEL 0.500 NAUTICAL\n"
    "MODE STATIONARY TWODIMENSIONAL\n"
    "COORDINATES CARTESIAN\n"
    "CGRID REGULAR 4971.87 6479.57 -100.5223 1500.0 1200.0 30 24 CIRCLE 36 0.035 1.0 34\n"
    "INPGRID BOTTOM REGULAR 4971.87 6479.57 -100.5223 30 24 50.0 50.0 EXCEPTION -999.0\n"
    "GEN3 WESTH\n"
    "OFF QUAD\n"
    "BREAKING CONSTANT 1.0 0.6\n"
    "FRICTION JONSWAP\n"
    "TRIAD\n"
    "POINTS 'IP' 5129.86 5687.40 &\n"
    "5424.82 5632.61 &\n"
    "5719.77 5577.83 &\n"
    "5506.99 6075.04 &\n"
    "5342.64 5190.18\n"
    "TABLE 'IP' NOHEAD 'IP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH\n"
    "SPEC 'IP' SPEC2D 'IP.sp2'\n"
    "COMPUTE\n"
    "STOP\n";

TEST_F(Swread, Study) {
    expect_reads(std::string(kOuterWind), "the outer grid with wind", {}, {}, 2);
    expect_reads(std::string(kTransect), "the transect", {}, {}, 2);
    expect_reads(std::string(kInner), "the inner grid", {}, {}, 2);
}

// A session for each command: the commands of one run, then STOP.
struct Case {
    std::string_view commands;
    std::string_view what;
};

TEST_F(Swread, Project) {
    for (const Case& c : {
             Case{"PROJECT 'BCU' 'OUTR'\n  'first title'\n  'second title'\n  'third title'\n",
                  "PROJECT with titles"},
             Case{"PROJ 'name' 'nr'\n", "PROJECT without titles"},
             Case{"PROJECT 'name'\n", "PROJECT without its run number"},
             Case{"PROJECT 'a name that is too long' 'longnr'\n 'a title'\n",
                  "PROJECT with names that are too long"},
             Case{"PROJECT NAME='named' NR='12'\n", "PROJECT with named data"},
             Case{"project 'lower' 'case'\n", "project in lower case"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

TEST_F(Swread, Set) {
    for (const Case& c : {
             Case{"SET LEVEL=0.5 NOR=90. DEPMIN=0.1 MAXMES=50 MAXERR=2 GRAV=9.8 RHO=1030. "
                  "CDCAP=0.003 USCAP=100. INRHOG=1 HSRERR=0.2 NAUTICAL PWTAIL=4.5 "
                  "FROUDMAX=0.9 ICEWIND=0.5 EXCMARK=3 SORT=45. NSWEEP=2 CURV\n",
                  "SET with every option named"},
             Case{"SET 0.5 90. 0.1 50 2 9.8 1030. 0.003 100. 1 0.2 CARTESIAN 3.5\n",
                  "SET with its options in order"},
             Case{"SET NAUT\nSET SORT=-100.\nSET SORT=725.\n", "SET SORT in each convention"},
             Case{"SET PWTAIL=0.5\n", "SET with a wrong PWTAIL"},
             Case{"SET LEVEL 1. NAUT\nSET CART\n", "SET NAUTICAL, then CARTESIAN"},
             Case{"SET PRINTF=17 PRTEST=18\nQQQ\n", "SET with other PRINT and test units"},
             Case{"SET\n", "SET without options"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    expect_reads_commands("SET NAUT\n", "SET with test output",
                          [](model::Modules& m) { m.ocpcomm4.itest = 20; });
}

TEST_F(Swread, Mode) {
    for (const Case& c : {
             Case{"MODE NONSTATIONARY ONEDIMENSIONAL NOUPDATE\n", "MODE NONSTATIONARY 1D"},
             Case{"MODE DYNAMIC TWODIMENSIONAL\n", "MODE DYNAMIC 2D"},
             Case{"MODE STATIONARY\n", "MODE STATIONARY"},
             Case{"MODE\n", "MODE without options"},
             Case{"MODE STAT\nMODE NONST\n", "MODE NONSTATIONARY after STATIONARY"},
             Case{"MODE NONST\nMODE STAT\n", "MODE STATIONARY after NONSTATIONARY"},
             Case{"MODE STAT TWOD\nMODE ONED\nMODE TWOD\n", "MODE in turns"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    expect_reads_commands("MODE NONST ONED\n", "MODE ONED in a parallel run",
                          [](model::Modules& m) { m.m_parall.parll = true; });
}

TEST_F(Swread, Coordinates) {
    for (const Case& c : {
             Case{"COORDINATES CARTESIAN\n", "COORDINATES CARTESIAN"},
             Case{"COORDINATES SPHERICAL CCM REPEATING\n", "COORDINATES SPHERICAL CCM"},
             Case{"COORD SPHE 6367444.7 QC\n", "COORDINATES SPHERICAL with REARTH and QC"},
             Case{"COORDINATES SPHERICAL\n", "COORDINATES SPHERICAL by default"},
             Case{"COORDINATES CART REP\n", "COORDINATES CARTESIAN REPEATING"},
             Case{"COORDINATES QQQ\n", "COORDINATES with an unknown keyword"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

// A curvilinear grid's coordinates, which SWAN reads with READINP, set
// before CGRID so that SWAN does not leave them undefined.
void curvilinear_coordinates(model::Modules& m) {
    auto& g = m.m_genarr;
    g.xcgrid.allocate({11, 9});
    g.ycgrid.allocate({11, 9});
    for (int j = 1; j <= 9; ++j) {
        for (int i = 1; i <= 11; ++i) {
            g.xcgrid(i, j) = 100.F * static_cast<float>(i) + 3.F * static_cast<float>(j * j);
            g.ycgrid(i, j) = 75.F * static_cast<float>(j) - 2.F * static_cast<float>(i);
        }
    }
}

TEST_F(Swread, Cgrid) {
    for (const Case& c : {
             Case{"CGRID REGULAR 5000. 8000. -100.5223 5000. 3000. 20 12 CIRCLE 36 0.035 1.0 34\n",
                  "CGRID with all its data"},
             Case{"CGRID 0. 0. 30. 1000. 500. 10 5 CIRCLE 36 0.05 1.0\n",
                  "CGRID with MSC from FLOW and FHIGH"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 36 FLOW=0.05 MSC=20\n",
                  "CGRID with FHIGH from FLOW and MSC"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 36 FHIGH=1. MSC=20\n",
                  "CGRID with FLOW from FHIGH and MSC"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 36 0.05\n", "CGRID with FLOW alone"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 SECTOR 200. 340. 28 0.05 1.0 30\n",
                  "CGRID with a sector"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 SECTOR 300. 60. 24 0.05 1.0 30\n",
                  "CGRID with a sector across zero"},
             Case{"SET NAUT\nCGRID 0. 0. 0. 1000. 500. 10 5 SECTOR 200. 340. 28 0.05 1.0 30\n",
                  "CGRID with a nautical sector"},
             Case{"CGRID 0. 0. 725. 1000. 500. 10 5 CIRCLE 36 0.05 1.0 30\n",
                  "CGRID turned more than a circle"},
             Case{"CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 30\n", "CGRID UNSTRUCTURED"},
             Case{"MODE ONED\nCGRID 0. 0. 0. 800. 10. 80 3 CIRCLE 36 0.05 1. 30\n",
                  "CGRID in 1D with YLENC and MYC"},
             Case{"MODE ONED\nCGRID 0. 0. 0. 800. 0. 80 0 CIRCLE 36 0.05 1. 30\n", "CGRID in 1D"},
             Case{"COORDINATES SPHERICAL\nCGRID 170. -40. 0. 2. 1. 20 10 CIRCLE 36 0.05 1. 30\n",
                  "CGRID in spherical coordinates"},
             Case{"COORDINATES CART REP\nCGRID 0. 0. 0. 360. 100. 36 10 CIRCLE 36 0.05 1. 30\n",
                  "CGRID of a repeating grid"},
             Case{"CGRID REG XPC=10. YPC=20. ALPC=5. XLENC=100. YLENC=50. MXC=4 MYC=2 CIR MDC=12 "
                  "FLOW=0.1 FHIGH=0.5 MSC=10\n",
                  "CGRID with named data"},
             Case{"cgrid 0. 0. 0. 100. 50. 4 2 circle 12 0.1 0.5 10\n", "cgrid in lower case"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    expect_reads_commands("CGRID 0. 0. 0. 1000. 500. 10 5 CIRCLE 36 0.05 1.0 30\n",
                          "CGRID with test output",
                          [](model::Modules& m) { m.ocpcomm4.itest = 20; });
    expect_reads_commands("CGRID CURVILINEAR 10 8 EXC 9999. 9998. 30. CIRCLE 24 0.05 1.0 25\n",
                          "CGRID CURVILINEAR", [](model::Modules& m) {
                              curvilinear_coordinates(m);
                              m.ocpcomm4.itest = 30;
                          });
    expect_reads_commands("CGRID CURV 10 8 CIRCLE 24 0.05 1.0 25\n",
                          "CGRID CURVILINEAR without exceptions", curvilinear_coordinates);
}

TEST_F(Swread, WindAndGrowth) {
    for (const Case& c : {
             Case{"WIND 8.00 75.00\n", "WIND"},
             Case{"WIND 12. -30. 0.5\n", "WIND with ASTD"},
             Case{"SET NAUT\nWIND 8. 75.\n", "WIND in the nautical convention"},
             Case{"WIND\n", "WIND without data"},
             Case{"GEN1 1.1 2.2 3.3 4.4 5.5 6.6 7.7 8.8\nWIND 5. 10.\n", "GEN1, then WIND"},
             Case{"WIND 5. 10.\nGEN1\n", "WIND, then GEN1"},
             Case{"GEN2 1.1 2.2 3.3 4.4 5.5 6.6 7.7 8.8 9.9 10.1\n", "GEN2"},
             Case{"SET PWTAIL=4.\nGEN2\n", "GEN2 with PWTAIL 4"},
             Case{"WIND 5. 10.\nGEN3 JANSSEN 4.5 0.5\n", "GEN3 JANSSEN"},
             Case{"GEN3 KOMEN 2.36E-5 3.02E-3 DRAG FIT AGROW 0.002\n", "GEN3 KOMEN"},
             Case{"GEN3 YAN DRAG SWELL\n", "GEN3 YAN"},
             Case{"GEN3 WESTH 5.0E-5 1.75E-3 DRAG WU\n", "GEN3 WESTHUYSEN"},
             Case{"GEN3\n", "GEN3 by default"},
             Case{"WIND 10. 0.\nGEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP AGROW\n",
                  "GEN3 BABANIN UP"},
             Case{"GEN3 BAB 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 DOWN VECTAU TRUE10\n",
                  "GEN3 BABANIN DOWN"},
             Case{"GEN3 BAB 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 SIDE\n",
                  "GEN3 BABANIN with neither UP nor DOWN"},
             Case{"GEN3 ST6 5.7E-7 8.0E-6 4.0 4.0 DOWN FAN SCATAU U10P 1.1 DEBIAS 0.9\n",
                  "GEN3 ST6 with its options"},
             Case{"GEN3 ST6\n", "GEN3 ST6 by default"},
             Case{"GEN3 ST6 UP ECMWF VECTAU TRUE10\n", "GEN3 ST6 with other options"},
             Case{"GEN3 ST6\nGEN3 KOMEN\n", "GEN3 KOMEN after ST6"},
             Case{"MODE NONST\nGEN3 KOMEN\n", "GEN3 in a nonstationary run"},
             Case{"GEN4\n", "GEN4"},
             Case{"GROWTH G1 1.1 2.2 3.3 4.4 5.5 6.6 7.7 8.8 9.9 10.1 11.1 12.1 13.1\n",
                  "GROWTH G1"},
             Case{"WIND 5. 10.\nGROWTH SNY2\n", "GROWTH SNYDER2"},
             Case{"GROWTH G3 JANSSEN 4.5 AGROW\n", "GROWTH G3 JANSSEN"},
             Case{"GROWTH G3 JANS 0.5\n", "GROWTH G3 JANSSEN with a wrong PWTAIL"},
             Case{"MODE NONST\nPARW G3 YAN\n", "PARWIND G3 YAN"},
             Case{"GROWTH\n", "GROWTH by default"},
             Case{"GROWTH QQQ\n", "GROWTH with an unknown keyword"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

TEST_F(Swread, Dissipation) {
    for (const Case& c : {
             Case{"WCAP KOMEN 2.36E-5 3.02E-3 2. 1. 1.\n", "WCAP KOMEN"},
             Case{"WCAP KOM\nWCAP KOM\n", "WCAP KOMEN twice"},
             Case{"WCAP JANSSEN 4.5 0.5 4.0\n", "WCAP JANSSEN"},
             Case{"WCAP JANS 4.5 0.5 1.0\n", "WCAP JANSSEN with a wrong PWTAIL"},
             Case{"WCAP LHIG 1.\n", "WCAP LHIG"},
             Case{"WCAP BJ 0.88 1.\n", "WCAP BJ"},
             Case{"WCAP KBJ 0.88 1. 0.75\n", "WCAP KBJ"},
             Case{"WCAP AB 5.0E-5 1.75E-3 CURRENT 0.8\n", "WCAP AB with currents"},
             Case{"WCAP\n", "WCAP by default"},
             Case{"WCAP QQQ\n", "WCAP with an unknown keyword"},
             Case{"GEN3 BAB 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP\nWCAP KOM\n",
                  "WCAP KOMEN after GEN3 BABANIN"},
             Case{"SSWELL ROGERS 1.2 0.007\n", "SSWELL ROGERS"},
             Case{"SSWELL ARDHUIN 1.2\n", "SSWELL ARDHUIN"},
             Case{"SSWELL ZIEGER 0.00025\n", "SSWELL ZIEGER"},
             Case{"SSWELL\nSSWELL\n", "SSWELL twice"},
             Case{"SSWELL QQQ\n", "SSWELL with an unknown keyword"},
             Case{"BREAKING\n", "BREAKING by default"},
             Case{"BREAKING CONSTANT 1.0 0.6\n", "BREAKING CONSTANT"},
             Case{"BREAKING VARIABLE 1.5 0.55 0.81 0.73 0.88 0.012 DIRECTIONAL 15.\n",
                  "BREAKING VARIABLE"},
             Case{"BREAKING NELSON FREQDEP 2.5 0.1 0.8\n", "BREAKING NELSON"},
             Case{"BREAKING RUESSINK 1. 0.76 0.29\n", "BREAKING RUESSINK"},
             Case{"BREAKING TG 1. 0.42 4.\n", "BREAKING TG"},
             Case{"BREAKING BKD 1. 0.54 7.59 -8.06 8.09 95. 12.\n", "BREAKING BKD"},
             Case{"BREAKING ASYMPTOTIC 1. 0.6 0.8 DIR FREQ\n", "BREAKING ASYMPTOTIC"},
             Case{"BREAKING QQQ\n", "BREAKING with an unknown keyword"},
             Case{"FRICTION\n", "FRICTION by default"},
             Case{"FRICTION JONSWAP\n", "FRICTION JONSWAP"},
             Case{"FRICTION JONSWAP CONSTANT 0.067\n", "FRICTION JONSWAP CONSTANT"},
             Case{"FRICTION JONSWAP VARIABLE 0.038 0.067 10. 30.\n", "FRICTION JONSWAP VARIABLE"},
             Case{"FRICTION COLLINS 0.015 0.01\n", "FRICTION COLLINS"},
             Case{"FRICTION MADSEN 0.05\n", "FRICTION MADSEN"},
             Case{"FRICTION RIPPLES 2.65 0.0001\n", "FRICTION RIPPLES"},
             Case{"FRICTION QQQ\n", "FRICTION with an unknown keyword"},
             Case{"VEGETATION 1 2. 0.01 100 1.\n", "VEGETATION of one layer"},
             Case{"VEGE 1 2. 0.01 100 1. 0.5 0.02 50 0.8\n", "VEGETATION of two layers"},
             Case{"VEGE 2 2. 0.01 100 1. 0.5 0.02 50 0.8\n",
                  "VEGETATION of two layers with IVEG 2"},
             Case{"VEGE 1 -2. -0.01 0 -1.\n", "VEGETATION with wrong values"},
             Case{"TURBULENCE 0.01\n", "TURBULENCE"},
             Case{"TURB 0.02 CURRENT 0.005\nTURB 0.03 CUR\n", "TURBULENCE with currents"},
             Case{"MUD 1. 1300. 0.0076 1000. 1.3E-6\n", "MUD"},
             Case{"ICE 0.5 1.\n", "ICE"},
             Case{"IC4M2 0.5 1. 2. 3. 4. 5. 6. 7.\n", "IC4M2"},
             Case{"SICE\n", "SICE by default"},
             Case{"SICE R19 0.1 0.2 0.3 0.4 0.5 0.6 0.7\n", "SICE R19"},
             Case{"SICE D15 0.2\n", "SICE D15"},
             Case{"SICE M18 0.1\n", "SICE M18"},
             Case{"SICE R21B 3. 5.\n", "SICE R21B"},
             Case{"SICE QQQ\n", "SICE with an unknown keyword"},
             Case{"CICE\n", "CICE"},
             Case{"CICE ADCICE 60.\n", "CICE ADCICE"},
             Case{"CICE QQQ\n", "CICE with an unknown keyword"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

TEST_F(Swread, Interactions) {
    for (const Case& c : {
             Case{"QUADRUPL 2 0.25 3.0E7 5.5 0.833333 -1.25\n", "QUADRUPL"},
             Case{"QUAD\n", "QUADRUPL without data"},
             Case{"TRIAD\n", "TRIAD by default"},
             Case{"TRIAD LTA 1.1 2.5 50.\n", "TRIAD LTA"},
             Case{"TRIAD DCTA 4.4 1.3 NONCOLLINEAR\n", "TRIAD DCTA NONCOLLINEAR"},
             Case{"TRIAD SPB 0.9 0.95 0.1 -1. BIPHASE SAPR 1.5\n", "TRIAD SPB with BIPHASE SAPR"},
             Case{"TRIAD FTIM 1. -1. BIPHASE DEWIT 0.5\n", "TRIAD FTIM with BIPHASE DEWIT"},
             Case{"TRIAD DCTA BIPHASE ELDEBERKY 0.7 TRANSFER FG\n",
                  "TRIAD with BIPHASE ELDEBERKY and TRANSFER"},
             Case{"TRIAD SPB BIPHASE SAPR 0.\n", "TRIAD with a zero SAPR"},
             Case{"TRIAD DCTA TRANSFER MS\n", "TRIAD TRANSFER MS"},
             Case{"TRIAD DCTA TRA BR\n", "TRIAD TRANSFER BR"},
             Case{"TRIAD DCTA TRA\n", "TRIAD TRANSFER by default"},
             Case{"TRIAD ITRIAD=1 1.1 2.5 50. 0.7 0.15 2.\n", "TRIAD by number 1"},
             Case{"TRIAD ITRIAD=2 0.9 0.95 0.1 -1.\n", "TRIAD by number 2"},
             Case{"TRIAD ITRIAD=3 1. -1.\n", "TRIAD by number 3"},
             Case{"TRIAD ITRIAD=5 4.4 1.3\n", "TRIAD by number 5"},
             Case{"TRIAD ITRIAD=11 0.05 2.5\n", "TRIAD by number 11"},
             Case{"TRIAD ITRIAD=4\n", "TRIAD by number 4"},
             Case{"TRIAD 1 1.1\n", "TRIAD with data before a keyword"},
             Case{"NL3\n", "NL3"},
             Case{"MDIA LAMBDA 0.25 0.3 CNL4 3.0E7 2.5E7\n", "MDIA with CNL4"},
             Case{"MDIA LAMBDA 0.25 0.3 CNL4_12 3.0E7 2.9E7 2.5E7 2.4E7\n", "MDIA with CNL4_12"},
             Case{"LIMITER 10. 1.\n", "LIMITER"},
             Case{"DIFFRACTION 1 0.2 5 1.\n", "DIFFRACTION"},
             Case{"DIFFR\n", "DIFFRACTION by default"},
             Case{"BRAGG 1 3 5. FT\n", "BRAGG FT"},
             Case{"BRAGG\n", "BRAGG by default"},
             Case{"SCATTERING 1 GRID RFAC 2. TRUNC 1. 0.5\n", "SCATTERING with RFAC"},
             Case{"SCAT 2 GRID K 0.1 0.2 1. 2. 10 20 TRU 0.5\n", "SCATTERING with a k grid"},
             Case{"QC GRID WIDTH 0.5\n", "QC with a wrong RFAC"},
             Case{"QC TRUNC QMAX=0.5\n", "QC with QMAX alone"},
             Case{"SCAT QQQ\n", "SCATTERING with an unknown keyword"},
             Case{"NEGATINP 0.1\n", "NEGATINP"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

// The bottom spectrum of 3 by 2 values that the error cases start with, as
// SWAN leaves the values it does not read undefined.
void bottom_spectrum(model::Modules& m) {
    auto& b = m.swanbraggscat;
    b.botspc.allocate({3, 2});
    for (int jk = 1; jk <= 2; ++jk) {
        for (int ik = 1; ik <= 3; ++ik) {
            b.botspc(ik, jk) = 9.F + static_cast<float>(ik + 3 * jk);
        }
    }
}

TEST_F(Swread, BraggFile) {
    // A bottom spectrum of 3 by 2 values (MKX 2, MKY 1), in each layout.
    const std::map<std::string, std::string> files = {
        {"rows.dat", "1234.5 2345.6 3456.7\n4567.8 5678.9 6789.1\n"},
        {"one.dat", "1234.5 2345.6\n3456.7 4567.8\n5678.9 6789.1\n"},
        {"columns.dat", "1234.5 2345.6\n3456.7 4567.8\n5678.9 6789.1\n"},
        {"short.dat", "1234.5 2345.6 3456.7\n"},
        {"bad.dat", "1234.5 x 3456.7\n4567.8 5678.9 6789.1\n"},
    };
    for (const Case& c : {
             Case{"BRAGG 1 2 5. FILE 'rows.dat' 1 2 1 0.13 0.71\n", "BRAGG FILE with IDLA 1"},
             Case{"BRAGG 1 2 5. FILE 'one.dat' 2 2 1 0.5 0.3\n", "BRAGG FILE with IDLA 2"},
             Case{"BRAGG 1 2 5. FILE 'rows.dat' 3 2 1 0.7\n", "BRAGG FILE with IDLA 3"},
             Case{"BRAGG 1 2 5. FILE 'one.dat' 4 2 1 0.7\n", "BRAGG FILE with IDLA 4"},
             Case{"BRAGG 1 2 5. FILE 'columns.dat' 5 2 1 0.5 0.3\n", "BRAGG FILE with IDLA 5"},
             Case{"BRAGG 1 2 5. FILE 'one.dat' 6 2 1 0.5 0.3\n", "BRAGG FILE with IDLA 6"},
             Case{"BRAGG 2 3 FILE 'rows.dat' IDLA=1 MKX=2 MKY=1 DKX=0.5\n", "BRAGG FILE by name"},
             Case{"BRAGG 1 2 5. FILE 'missing.dat' 1 2 1 0.5 0.3\n",
                  "BRAGG FILE that does not exist"},
         }) {
        expect_reads(std::string(c.commands) + "STOP\n", c.what, {}, files);
    }
    for (const Case& c : {
             Case{"BRAGG 1 2 5. FILE 'short.dat' 1 2 1 0.5 0.3\n", "BRAGG FILE that ends too soon"},
             Case{"BRAGG 1 2 5. FILE 'short.dat' 2 2 1 0.5 0.3\n",
                  "BRAGG FILE that ends too soon, read at once"},
             Case{"BRAGG 1 2 5. FILE 'bad.dat' 3 2 1 0.5 0.3\n", "BRAGG FILE with bad data"},
         }) {
        expect_reads(std::string(c.commands) + "STOP\n", c.what, bottom_spectrum, files);
    }
}

TEST_F(Swread, Off) {
    for (const Case& c : {
             Case{"OFF QUAD\n", "OFF QUADRUPL"},
             Case{"OFF REFRAC\n", "OFF REFRAC"},
             Case{"OFF FSHIFT\n", "OFF FSHIFT"},
             Case{"OFF BREAKING\n", "OFF BREAKING"},
             Case{"OFF WCAPPING\n", "OFF WCAPPING"},
             Case{"WIND 5. 5.\nOFF WINDGROWTH\n", "OFF WINDGROWTH"},
             Case{"OFF BNDCHK\n", "OFF BNDCHK"},
             Case{"OFF RESCALE\n", "OFF RESCALE"},
             Case{"OFF SOURCES\n", "OFF SOURCES"},
             Case{"WIND 5. 5.\nGEN3\nBREAKING\nFRICTION\nTRIAD\nOFF SOURCES\n",
                  "OFF SOURCES after the source terms"},
             Case{"OFF QQQ\n", "OFF with an unknown keyword"},
             Case{"OFF\n", "OFF without a keyword"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

TEST_F(Swread, Numerics) {
    for (const Case& c : {
             Case{"NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 50 0.01 0.1\n",
                  "NUMERIC STOPC STATIONARY"},
             Case{"NUM STOPC DABS=0.01 DREL=0.02 CURVAT=0.01 NPNTS=98. DTABS=500. CURVT=500. "
                  "NONST 5 LIMITER=0.2\n",
                  "NUMERIC STOPC NONSTATIONARY"},
             Case{"NUM STOPC ITERMX 20\n", "NUMERIC STOPC with ITERMX"},
             Case{"NUM ACCUR 0.02 0.02 0.02 98. STAT 40 0.01\n", "NUMERIC ACCUR STATIONARY"},
             Case{"NUM ACCUR NONST 3 0.2\n", "NUMERIC ACCUR NONSTATIONARY"},
             Case{"NUM ACCUR ITERMX 15\n", "NUMERIC ACCUR with ITERMX"},
             Case{"NUM DIRIMPL 0.5 2. DEP\n", "NUMERIC DIRIMPL"},
             Case{"NUM DIRIMPL 0.5 0. WNUM\n", "NUMERIC DIRIMPL without refraction"},
             Case{"NUM REFRL 0.5 2.\n", "NUMERIC REFRLIM"},
             Case{"NUM SIGIMPL 0.5 0.01 0.001 1 20\n", "NUMERIC SIGIMPL"},
             Case{"NUM IMP\n", "NUMERIC IMP"},
             Case{"NUM SIGEXPL 0.5 0.8\n", "NUMERIC SIGEXPL"},
             Case{"NUM EXP\n", "NUMERIC EXP"},
             Case{"NUM FIL 0.1\n", "NUMERIC FILTER"},
             Case{"NUM CTHETA 0.8 CSIGMA 0.7\n", "NUMERIC CTHETA and CSIGMA"},
             Case{"NUM CT CS\n", "NUMERIC CTHETA and CSIGMA by default"},
             Case{"NUM SETUP 0.0001 1 30\n", "NUMERIC SETUP"},
             Case{"NUM STOPC DIRIMPL 0.5 REFRL SIGIMPL CT 0.5 CS 0.5 SETUP\n",
                  "NUMERIC with every part"},
             Case{"NUMERIC\n", "NUMERIC without data"},
             Case{"PROP BSBT\n", "PROP BSBT"},
             Case{"PROP GSE 3600.\n", "PROP GSE"},
             Case{"PROP GSE 1. HR FLUXLIM\n", "PROP GSE with a unit"},
             Case{"PROP FLUXLIM\n", "PROP FLUXLIM"},
             Case{"PROP\n", "PROP without data"},
             Case{"SETUP 0.5\n", "SETUP"},
             Case{"COORDINATES SPHERICAL\nSETUP\n", "SETUP in spherical coordinates"},
             Case{"CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 30\nSETUP\n",
                  "SETUP on an "
                  "unstructured grid"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 CIRCLE 36 0.05 1.0 30\nSURFBEAT 0.02 1000 0.1 "
                  "UNIFORM\n",
                  "SURFBEAT"},
             Case{"CGRID 0. 0. 0. 1000. 500. 10 5 CIRCLE 36 0.05 1.0 30\nSURFB LOG\n",
                  "SURFBEAT LOGARITHMIC"},
             Case{"MODE ONED\nCGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 30\nSURFB\n",
                  "SURFBEAT in 1D and on an unstructured grid"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    expect_reads_commands("SETUP\n", "SETUP in a parallel run",
                          [](model::Modules& m) { m.m_parall.parll = true; });
}

TEST_F(Swread, OutputOptions) {
    for (const Case& c : {
             Case{"OUTPUT OPTIONS '#' TABLE 12 BLOCK 5 100 SPEC 6 50\n", "OUTPUT OPTIONS"},
             Case{"OUTP OPT TABLE 17\n", "OUTPUT OPTIONS with a field too large"},
             Case{"OUTP OPT TAB 7\n", "OUTPUT OPTIONS with a field too small"},
             Case{"OUTP BLOCK 10 10000\n", "OUTPUT OPTIONS BLOCK with values too large"},
             Case{"OUTP SPEC 10 10000\n", "OUTPUT OPTIONS SPEC with values too large"},
             Case{"OUTP OPT TAB BLO SPEC\n", "OUTPUT OPTIONS by default"},
             Case{"OUTP QUA\n", "OUTPUT QUANT"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    expect_reads_commands("OUTPUT OPTIONS '!' TABLE 12 BLOCK 5 100 SPEC 6 50\n",
                          "OUTPUT OPTIONS with test output",
                          [](model::Modules& m) { m.ocpcomm4.itest = 30; });
}

TEST_F(Swread, Quantity) {
    for (const Case& c : {
             Case{"QUANTITY HS 'Hsig' 'significant wave height' 0. 50. -9.\n", "QUANTITY HSIGN"},
             Case{"QUANT DIR 'Dir' PROBLEM\n", "QUANTITY DIR in problem coordinates"},
             Case{"QUANT DIR USER\n", "QUANTITY DIR in user coordinates"},
             Case{"QUANT XP YP DEP 'D' FRAME\n",
                  "QUANTITY of three quantities in frame coordinates"},
             Case{"QUANT TM01 FMIN=0.05 FMAX=0.5\n", "QUANTITY TM01 with a range"},
             Case{"QUANT TM01 FMIN=0.5 FMAX=0.05\n", "QUANTITY with FMIN above FMAX"},
             Case{"QUANT HS FMIN=0.1\n", "QUANTITY HSIGN with a range"},
             Case{"QUANT TSEC REF=20260101.000000\n", "QUANTITY TSEC"},
             Case{"MODE NONST\nQUANT TSEC REF=20260101.000000\n", "QUANTITY TSEC nonstationary"},
             Case{"QUANT PER RPER POWER=2\n", "QUANTITY PER with POWER"},
             Case{"QUANT DSPR POWER=3\n", "QUANTITY DSPR with POWER"},
             Case{"QUANT WLEN FSWELL=0.1\n", "QUANTITY WLEN with FSWELL"},
             Case{"QUANT PTHSIGN PTRTP NOSWLL=3\n", "QUANTITY of partitions with NOSWLL"},
             Case{"QUANT QQQQ\n", "QUANTITY of an unknown quantity"},
             Case{"QUANT\n", "QUANTITY without quantities"},
             Case{"SET NAUT\nQUANT DIR PROBLEM\n", "QUANTITY DIR in the nautical convention"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

// The regular grid of 4 by 3 points that READINP and CGINIT would set up,
// with (2,2) inactive.
void computational_grid(model::Modules& m) {
    auto& c3 = m.swcomm3;
    auto& g = m.m_genarr;
    m.swcomm2.optg = 1;
    c3.mxc = 4;
    c3.myc = 3;
    c3.mcgrd = 12;
    c3.msc = 5;
    c3.mdc = 6;
    m.m_parall.mxcgl = 4;
    m.m_parall.mycgl = 3;
    m.m_parall.mxf = 1;
    m.m_parall.myf = 1;
    m.m_parall.iammaster = true;
    g.kgrpnt.allocate({4, 3});
    g.xcgrid.allocate({4, 3});
    g.ycgrid.allocate({4, 3});
    int index = 2;
    for (int j = 1; j <= 3; ++j) {
        for (int i = 1; i <= 4; ++i) {
            g.kgrpnt(i, j) = i == 2 && j == 2 ? 1 : index++;
            g.xcgrid(i, j) = 50.F * static_cast<float>(i - 1) + 0.5F;
            g.ycgrid(i, j) = 40.F * static_cast<float>(j - 1) - 0.25F;
        }
    }
    g.kgrbnd.allocate({2});
    g.spcsig.allocate({5});
    g.spcdir.allocate({6, 6});
    for (int is = 1; is <= 5; ++is) {
        g.spcsig(is) = 0.5F * static_cast<float>(is);
    }
    for (int id = 1; id <= 6; ++id) {
        const float theta = 1.0471976F * static_cast<float>(id - 1);
        g.spcdir(id, 1) = theta;
        g.spcdir(id, 2) = std::cos(theta);
        g.spcdir(id, 3) = std::sin(theta);
        g.spcdir(id, 4) = g.spcdir(id, 2) * g.spcdir(id, 2);
        g.spcdir(id, 5) = g.spcdir(id, 2) * g.spcdir(id, 3);
        g.spcdir(id, 6) = g.spcdir(id, 3) * g.spcdir(id, 3);
    }
    g.ac2.allocate({6, 5, 12});
    for (int k = 1; k <= 12; ++k) {
        for (int is = 1; is <= 5; ++is) {
            for (int id = 1; id <= 6; ++id) {
                g.ac2(id, is, k) = 1.E-3F * static_cast<float>(id + is) / static_cast<float>(k);
            }
        }
    }
}

TEST_F(Swread, Test) {
    for (const Case& c : {
             Case{"TEST 10 2\n", "TEST with ITEST and ITRACE"},
             Case{"TEST 0 0\n", "TEST without trace"},
             Case{"TEST ITRACE=1\n", "TEST by name"},
             Case{"INTES 20\nCOTES\nOUTES 10\n", "INTES, COTES and OUTES"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    // An inactive point is left out, with a message that shows SWAN's
    // undefined XP and YP, so the points are active.
    expect_reads_commands("TEST 1,0 POINTS IJ 0 0 3 2 2 1\n", "TEST with points",
                          computational_grid);
    expect_reads_commands("TEST 1,0 POINTS XY 0.5 -0.25 100.5 79.75 140. 60.\n",
                          "TEST with points in coordinates", [](model::Modules& m) {
                              computational_grid(m);
                              m.swcomm2.lxoffs = true;
                          });
    expect_reads_commands("TEST 1,0 POINTS IJ 0 0 PAR 'par' S1D 's1d' S2D 's2d'\n",
                          "TEST with points and files", computational_grid);
    // A TEST with points after one without would copy them past the end of
    // the XYTST the first allocated, so the points come first.
    expect_reads_commands("TEST 1,0 POINTS IJ 3 2\nTEST 1,0\n", "TEST twice, with points",
                          computational_grid);
    expect_reads_commands("TEST\n", "TEST by default, with ERRPTS", [](model::Modules& m) {
        m.ocpcomm4.printf = 17;
        m.ocpcomm4.prtest = 17;
        m.m_parall.iammaster = true;
    });
}

TEST_F(Swread, Hotfile) {
    expect_reads_commands("HOTFILE 'hot'\n", "HOTFILE before CGRID");
    expect_reads_commands("CGRID 0. 0. 0. 100. 50. 4 2 CIRCLE 12 0.1 0.5 10\nHOTFILE 'hot'\n",
                          "HOTFILE before READINP");
    for (const std::string_view keyword : {"HOTFILE", "RESTART", "BACKUP", "SAVE"}) {
        expect_reads_commands(std::string(keyword) + " 'hot' UNFORMATTED\n",
                              std::string(keyword) + " UNFORMATTED", computational_grid);
    }
    expect_reads_commands("HOTFILE 'hot' FREE\n", "HOTFILE FREE", computational_grid);
    expect_reads_commands("HOTFILE 'hot' UNFORMATTED\n", "HOTFILE in a run that has to stop",
                          [](model::Modules& m) {
                              computational_grid(m);
                              m.ocpcomm4.leverr = 4;
                          });
}

TEST_F(Swread, Initial) {
    for (const Case& c : {
             Case{"INITIAL DEFAULT\n", "INITIAL DEFAULT"},
             Case{"INITIAL ZERO\n", "INITIAL ZERO"},
             Case{"INIT PAR 1. 8. 270. 20.\n", "INITIAL PAR"},
             Case{"HOTFILE 'hot' UNFORMATTED\nINITIAL HOTSTART 'hot' UNFORMATTED\n",
                  "HOTFILE, then INITIAL HOTSTART from it"},
             Case{"HOTFILE 'hot' FREE\nINITIAL HOTSTART 'hot' FREE\n",
                  "HOTFILE FREE, then INITIAL HOTSTART from it"},
             Case{"INITIAL HOTSTART 'missing'\n", "INITIAL HOTSTART from a file that is not there"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what, computational_grid);
    }
}

TEST_F(Swread, Compute) {
    expect_reads("COMPUTE\nSTOP\n", "COMPUTE", {}, {}, 2);
    expect_reads("COMP STAT\nSTOP\n", "COMPUTE STATIONARY", {}, {}, 2);
    expect_reads("MODE NONST\nCOMPUTE STAT 20260101.000000\nSTOP\n",
                 "COMPUTE STATIONARY in a nonstationary run", {}, {}, 2);
    expect_reads("MODE NONST\nCOMPUTE NONST 20260101.000000 1. HR 20260102.000000\nSTOP\n",
                 "COMPUTE NONSTATIONARY", {}, {}, 2);
    expect_reads("MODE NONST\nCOMPUTE 20260101.000000 0.7 HR 20260101.050000\nSTOP\n",
                 "COMPUTE NONSTATIONARY with a step that is not a fraction", {}, {}, 2);
    expect_reads("MODE NONST\nCOMPUTE NONST 20260102.000000 1. HR 20260101.000000\nSTOP\n",
                 "COMPUTE NONSTATIONARY ending before it starts", {}, {}, 2);
    expect_reads(
        "MODE NONST\nCOMPUTE NONST 20260101.000000 600. SEC 20260101.010000\n"
        "COMPUTE NONST 20260101.020000 10 MIN 20260101.030000\n"
        "COMPUTE NONST 20260101.020000 1 DAY 20260103.000000\n"
        "COMPUTE STAT 20260101.000000\nSTOP\n",
        "COMPUTE after COMPUTE, and times before the current one", {}, {}, 5);
    expect_reads("COMPUTE\nCOMPUTE\nSTOP\n", "COMPUTE twice", {}, {}, 3);
    expect_reads("MODE NONST\nCOMPUTE\nSTOP\n", "COMPUTE NONSTATIONARY without times", {}, {}, 2);
    expect_reads(
        "COMPUTE\nSTOP\n", "the 301st COMPUTE", [](model::Modules& m) { m.swcomm3.ncompt = 299; },
        {}, 2);
}

TEST_F(Swread, Include) {
    expect_reads(
        "INCLUDE 'inc1'\nWIND 5. 5.\nSTOP\n", "INCLUDE of files that include others", {},
        {{"inc1", "SET LEVEL 1.\nINCLUDE 'inc2'\nMODE NONST\n"}, {"inc2", "COORD SPHE\n"}});
    std::map<std::string, std::string> files;
    for (int level = 1; level <= 10; ++level) {
        files["inc" + std::to_string(level)] = "SET LEVEL " + std::to_string(level) +
                                               ".\nINCLUDE 'inc" + std::to_string(level + 1) +
                                               "'\n";
    }
    expect_reads("INCLUDE 'inc1'\nSTOP\n", "INCLUDE too deep", {}, files);
    expect_reads("INCLUDE 'inc1'\nSTOP\n", "INCLUDE of a file that stops", {},
                 {{"inc1", "SET LEVEL 1.\nSTOP\n"}});
}

TEST_F(Swread, Errors) {
    for (const Case& c : {
             Case{"QQQ 1 2\n", "an unknown command"},
             Case{"POOL\nBOT\n", "POOL and BOTTOM, which are no longer used"},
             Case{"1. 2.\n", "data without a command"},
             Case{"\n\n   \n", "empty lines"},
             Case{"SET LEVEL 1. $ a comment\n$ another\n", "comments"},
             Case{"SET LEVEL 1. &\n NOR 90.\n", "a command on two lines"},
             Case{"GEN3 QQQ\n", "GEN3 with an unknown keyword"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
    expect_reads("SET LEVEL 1.\n", "the end of the file without STOP");
    expect_reads("SET LEVEL 1.\nSTOP\n", "with trace and test output", [](model::Modules& m) {
        m.ocpcomm4.itrace = 4;
        m.ocpcomm4.ltrace = true;
        m.ocpcomm4.itest = 200;
    });
}

// The grid that obstacles go on, with its frequencies and directions.
constexpr std::string_view kGrid = "CGRID 0. 0. 0. 1000. 500. 10 5 CIRCLE 12 0.05 1.0 4\n";

TEST_F(Swread, Obstacle) {
    for (const Case& c : {
             Case{"OBSTACLE TRANSM 0.5 REFL 0.3 LINE 100. 100. 200. 200.\n",
                  "OBSTACLE TRANSM REFL"},
             Case{"OBST DAM 1.5 2.6 0.15 LIN 0. 0. 10. 10. 20. 0.\n", "OBSTACLE DAM GODA"},
             Case{"OBST DAM DANG 1.5 0.5 2. LIN 0. 0. 10. 10.\n", "OBSTACLE DAM DANGREMOND"},
             Case{"OBST TRANS1 0.1 0.2 0.3 0.4 0.5 LIN 0. 0. 10. 10.\n", "OBSTACLE TRANS1D"},
             Case{"OBST TRANS1 0.1 0.2 LIN 0. 0. 10. 10.\n", "OBSTACLE TRANS1D, too short"},
             Case{"OBST TRFREQ 0.1 0.2 0.3 0.4 0.5 0.6 0.7 LIN 0. 0. 10. 10.\n",
                  "OBSTACLE TRFREQ, too long"},
             Case{"OBST TRANS2 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.1 0.2 0.3 LIN 0. 0. 10. 10.\n",
                  "OBSTACLE TRANS2D, too short"},
             Case{"OBST TRANS1 1.5 -0.1 LIN 0. 0. 10. 10.\n",
                  "OBSTACLE TRANS1D with wrong coefficients"},
             Case{"OBST FIG 0.5 1. 10. 20. 0.1 0.02 1.5 LIN 0. 0. 10. 10.\n", "OBSTACLE FIG"},
             Case{"OBST IG 0.5 HSS=1. TSS=10. LIN 0. 0. 10. 10.\n", "OBSTACLE IG by name"},
             Case{"OBST REFL 0.5 RDIFF 2 RFD 0.565 0.75 -21. 0.066 LIN 0. 0. 10. 10.\n",
                  "OBSTACLE REFL RDIFF RFD"},
             Case{"OBST REFL 1.5 RDIFF -1.5 RFD 0.5 0.7 2. 0.06 LIN 0. 0. 10. 10.\n",
                  "OBSTACLE REFL with wrong values"},
             Case{"OBST REFL RSPEC LIN 0. 0. 10. 10.\n", "OBSTACLE REFL RSPEC"},
             Case{"OBST FREEBOARD 2. 0.05 1. QUAY LIN 0. 0. 10. 10.\n", "OBSTACLE FREEBOARD"},
             Case{"OBST FREE 2. 1. 0.05 LIN 0. 0. 10. 10.\n", "OBSTACLE FREEBOARD, small GAMMAR"},
             Case{"OBST FREE 2. -1. 1. LIN 0. 0. 10. 10.\n", "OBSTACLE FREEBOARD, negative GAMMA"},
             Case{"OBST TRANS 0.8 REFL 0.8 LIN 0. 0. 10. 10.\n", "OBSTACLE with too much energy"},
             Case{"OBST TRANS 1.5 LIN 0. 0. 10. 10.\n", "OBSTACLE with a wrong TRANSM"},
             Case{"OBST LIN 0. 0. 10. 10.\nOBST LIN 20. 20. 30. 20. 40. 30.\n", "two OBSTACLES"},
             Case{"OBST LIN 0. 0.\n", "OBSTACLE of one corner point"},
         }) {
        expect_reads_commands(std::string(kGrid) + std::string(c.commands), c.what);
    }
    expect_reads_commands(
        "CGRID 0. 0. 0. 1000. 500. 10 5 SECTOR 0. 90. 12 0.05 1.0 4\n"
        "OBST FIG 0.5 1. 10. REFL 0.5 LIN 0. 0. 10. 10.\n",
        "OBSTACLE on a sector");
    expect_reads_commands("MODE ONED\n" + std::string(kGrid) + "OBST LIN 0. 0. 10. 0.\n",
                          "OBSTACLE in 1D");
}

TEST_F(Swread, InputGrid) {
    for (const Case& c : {
             Case{"INPGRID BOTTOM REGULAR 5000. 8000. -100.5223 20 12 250. 250. EXCEPTION -999.\n",
                  "INPGRID BOTTOM"},
             Case{"INP REG 0. 0. 0. 10 5 100. 100.\n", "INPGRID by default"},
             Case{"INPGRID CURRENT 0. 0. 0. 10 5 100. 100.\n", "INPGRID CURRENT"},
             Case{"INPGRID VX 0. 0. 0. 10 5 100. 100.\nINPGRID VY 0. 0. 0. 10 5 100. 100.\n",
                  "INPGRID VX and VY"},
             Case{"INPGRID FRICTION 0. 0. 0. 10 5 100. 100.\n", "INPGRID FRICTION"},
             Case{"INPGRID WIND 0. 0. 0. 10 5 100. 100.\n", "INPGRID WIND"},
             Case{"INPGRID WX 0. 0. 0. 10 5 100. 100.\nINPGRID WY 0. 0. 0. 10 5 100. 100.\n",
                  "INPGRID WX and WY"},
             Case{"INPGRID WLEVEL 0. 0. 0. 10 5 100. 100.\n", "INPGRID WLEVEL"},
             Case{"INPGRID ASTD 0. 0. 0. 10 5 100. 100.\n", "INPGRID ASTD"},
             Case{"INPGRID NPLANTS 0. 0. 0. 10 5 100. 100.\n", "INPGRID NPLANTS"},
             Case{"INPGRID TURBVISC 0. 0. 0. 10 5 100. 100.\n", "INPGRID TURBVISC"},
             Case{"INPGRID MUDLAYER 0. 0. 0. 10 5 100. 100.\n", "INPGRID MUDLAYER"},
             Case{"INPGRID AICE 0. 0. 0. 10 5 100. 100.\n", "INPGRID AICE"},
             Case{"INPGRID HICE 0. 0. 0. 10 5 100. 100.\n", "INPGRID HICE"},
             Case{"INPGRID HSS 0. 0. 0. 10 5 100. 100.\nINPGRID IGTM 0. 0. 0. 10 5 100. 100.\n"
                  "INPGRID IGDIR 0. 0. 0. 10 5 100. 100.\n",
                  "INPGRID HSS, TSS and DSS"},
             Case{"INPGRID IGHS 0. 0. 0. 10 5 100. 100.\nINPGRID TSS 0. 0. 0. 10 5 100. 100.\n"
                  "INPGRID DSS 0. 0. 0. 10 5 100. 100.\n",
                  "INPGRID IGHS, TSS and DSS"},
         }) {
        expect_reads_commands(std::string(c.commands), c.what);
    }
}

// Sessions start with the error levels SWMAIN sets before SWINIT, whatever
// an earlier test in this process stored, such as an error level at which
// STPNOW would stop every session.
TEST_F(Swread, StartsWithSwmainsErrorLevels) {
    const auto before = std::make_unique<model::Modules>();
    differential::load(*before);
    const auto stopped = std::make_unique<model::Modules>();
    differential::load(*stopped);
    stopped->ocpcomm4.leverr = 4;
    stopped->ocpcomm4.maxerr = 0;
    stopped->ocpcomm4.itrace = 2;
    differential::store(*stopped);
    const std::string levels = initial([](const model::Modules& m) {
        return std::format("{} {} {}", m.ocpcomm4.leverr, m.ocpcomm4.maxerr, m.ocpcomm4.itrace);
    });
    differential::store(*before);
    EXPECT_EQ(levels, "0 1 0");
}

// The corpus's command files, read twice as SWMAIN reads them: to COMPUTE,
// and then to STOP.
TEST_F(Swread, Corpus) {
    for (const std::string name :
         {"transect", "transect-breaking-constant", "outer", "outer-wind", "inner"}) {
        std::map<std::string, std::string> files;
        for (const auto& entry : std::filesystem::directory_iterator(
                 std::filesystem::path(BARRACUDA_CORPUS_DIR) / name)) {
            const std::string file = entry.path().filename().string();
            files[file] = differential::corpus_file(std::filesystem::path(name) / file);
        }
        if (name == "inner") {
            files["inner.nst"] = differential::inner_nest();
        }
        expect_reads(differential::corpus_file(std::filesystem::path(name) / "INPUT"),
                     "the corpus's " + name, {}, files, 2);
    }
}

TEST_F(Swread, ReadInput) {
    const std::map<std::string, std::string> files = {
        {"bot.dat", "10. 11. 12. 13. 14.\n9. 10. 11. 12. 13.\n8. 9. 10. 11. 12.\n"},
        {"bot2.dat", "20. 21. 22. 23. 24.\n19. 20. 21. 22. 23.\n18. 19. 20. 21. 22.\n"},
        {"coord.dat",
         "12. 112. 212. 312. 412.\n3. 103. 203. 303. 403.\n0. 100. 200. 300. 400.\n"
         "150. 148. 146. 144. 142.\n75. 73. 71. 69. 67.\n0. -2. -4. -6. -8.\n"},
    };
    const std::string grids =
        "CGRID 0. 0. 0. 400. 200. 4 2 CIRCLE 12 0.05 1. 10\n"
        "INPGRID BOTTOM REGULAR 0. 0. 0. 4 2 100. 100.\n";
    for (const Case& c : {
             Case{"READINP BOTTOM 1. 'bot.dat' 1 0 FREE\n", "READINP BOTTOM"},
             Case{"READINP BOTTOM 1. 'bot.dat' 1 0 FREE\nREADINP BOTTOM 2. 'bot2.dat' 1 0 FREE\n",
                  "READINP BOTTOM twice"},
             Case{"READ BOT 1. 'missing.dat' 1 0 FREE\n", "READINP of a file that is not there"},
         }) {
        expect_reads(grids + std::string(c.commands) + "STOP\n", c.what, {}, files);
    }
    expect_reads(
        "CGRID CURV 10 8 CIRCLE 12 0.05 1. 10\n"
        "INPGRID BOTTOM REGULAR 0. 0. 0. 4 2 100. 100.\n"
        "READINP BOTTOM 1. 'bot.dat' 1 0 FREE\nSTOP\n",
        "READINP BOTTOM on a curvilinear grid without coordinates", curvilinear_coordinates, files);
    expect_reads(
        "CGRID CURV 4 2 CIRCLE 12 0.05 1. 10\n"
        "READINP COORDINATES 1. 'coord.dat' 1 0 FREE\n"
        "INPGRID BOTTOM CURVILINEAR 0 0 4 2\n"
        "READINP BOTTOM 1. 'bot.dat' 1 0 FREE\nSTOP\n",
        "READINP BOTTOM on a curvilinear grid", {}, files);
    expect_reads(
        "CGRID UNSTRUCTURED CIRCLE 12 0.05 1. 10\n"
        "INPGRID BOTTOM REGULAR 0. 0. 0. 4 2 100. 100.\n"
        "READINP BOTTOM 1. 'bot.dat' 1 0 FREE\nSTOP\n",
        "READINP BOTTOM on an unstructured grid", {}, files);
}

// SWREAD stops at a BOUNDSPEC whose file is not there.
TEST_F(Swread, Boundary) {
    expect_reads(
        "CGRID 0. 0. 0. 400. 200. 4 2 CIRCLE 12 0.05 1. 10\n"
        "INPGRID BOTTOM REGULAR 0. 0. 0. 4 2 100. 100.\n"
        "READINP BOTTOM 1. 'bot.dat' 1 0 FREE\n"
        "BOUNDSPEC SIDE W CONSTANT FILE 'missing.sp2' 1\n"
        "BOUNDSPEC SIDE E CONSTANT PAR 1. 8. 270. 20.\nSTOP\n",
        "BOUNDSPEC with a file that is not there", {},
        {{"bot.dat", "10. 11. 12. 13. 14.\n9. 10. 11. 12. 13.\n8. 9. 10. 11. 12.\n"}});
}

}  // namespace
}  // namespace barracuda::swan
