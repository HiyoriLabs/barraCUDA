// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "modules_bridge.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fortran/character.hpp"

// support/probe.f90: SWAN module variables as Fortran code sees them.
extern "C" {
void probe_set();
int probe_mcgrd();
int probe_oned();
float probe_pnums(int i);
int probe_projid_is(const char* text);
int probe_ac2_allocated();
int probe_ac2_bound(int dim, int upper);
float probe_ac2(int id, int is, int ip);
}

namespace barracuda::differential {
namespace {

using fortran::Bounds;

TEST(ModulesBridge, LoadReadsWhatFortranSet) {
    probe_set();
    model::Modules m;
    load(m);
    EXPECT_TRUE(m.ocpcomm2.projid == "probe");
    EXPECT_EQ(m.swcomm3.mcgrd, 42);
    EXPECT_EQ(m.swcomm3.grav, 9.81F);
    EXPECT_EQ(m.swcomm3.pnums(7), -3.5F);
    EXPECT_TRUE(m.swcomm3.oned);
    const auto& ac2 = m.m_genarr.ac2;
    ASSERT_TRUE(ac2.allocated());
    EXPECT_EQ(ac2.lbound(0), 0);
    EXPECT_EQ(ac2.ubound(0), 2);
    EXPECT_EQ(ac2.lbound(1), -1);
    EXPECT_EQ(ac2.ubound(1), 1);
    EXPECT_EQ(ac2.lbound(2), 3);
    EXPECT_EQ(ac2.ubound(2), 4);
    EXPECT_EQ(ac2(2, -1, 4), 392.0F);
    EXPECT_EQ(ac2(0, 1, 3), 310.0F);
}

TEST(ModulesBridge, StoreWritesWhatFortranReads) {
    model::Modules m;
    m.ocpcomm2.projid = "stored";
    m.swcomm3.mcgrd = 7;
    m.swcomm3.oned = true;
    m.swcomm3.pnums(3) = 0.25F;
    m.m_genarr.ac2.allocate({Bounds{1, 2}, Bounds{0, 1}, Bounds{-1, 0}});
    m.m_genarr.ac2(2, 1, -1) = 6.5F;
    store(m);
    EXPECT_EQ(probe_projid_is(fortran::Character<16>("stored").data()), 1);
    EXPECT_EQ(probe_mcgrd(), 7);
    EXPECT_EQ(probe_oned(), 1);
    EXPECT_EQ(probe_pnums(3), 0.25F);
    ASSERT_EQ(probe_ac2_allocated(), 1);
    EXPECT_EQ(probe_ac2_bound(1, 1), 2);
    EXPECT_EQ(probe_ac2_bound(3, 0), -1);
    EXPECT_EQ(probe_ac2(2, 1, -1), 6.5F);

    m.m_genarr.ac2.deallocate();
    store(m);
    EXPECT_EQ(probe_ac2_allocated(), 0);
}

TEST(ModulesBridge, RoundTripKeepsEveryVariable) {
    probe_set();
    model::Modules first;
    load(first);
    store(first);
    model::Modules second;
    load(second);
    EXPECT_TRUE(differences(first, second).empty());
}

TEST(ModulesBridge, DifferencesNameTheVariableAndTheFirstElement) {
    model::Modules a;
    a.m_genarr.ac2.allocate({Bounds{2}, Bounds{2}, Bounds{2}});
    model::Modules b = a;
    b.swcomm3.mcgrd = 1;
    b.m_genarr.ac2(2, 1, 1) = 1.0F;
    b.m_genarr.ac2(1, 2, 2) = -0.0F;
    const auto lines = differences(a, b);
    ASSERT_EQ(lines.size(), 2U);
    EXPECT_EQ(lines[0], "SWCOMM3::MCGRD: 0 vs 1");
    EXPECT_EQ(lines[1].rfind("M_GENARR::AC2: 2 of 8 elements differ; first at element 1 ", 0), 0U)
        << lines[1];
}

TEST(ModulesBridge, StoreThenLoadKeepsEveryListNode) {
    model::Modules m;
    auto& ops = m.outp_data.fops;
    ops[0].pstype = "R";
    ops[0].psname = "frame";
    ops[0].opr(5) = 0.5F;
    ops[0].xp.allocate({Bounds{2}});
    ops[0].xp(2) = 1.5F;
    ops[0].xq.allocate({Bounds{0, 1}});
    ops[0].xq(0) = -2.0F;
    ops.emplace_back();
    ops[1].pstype = "P";
    ops[1].mip = 7;
    ops[1].yp.allocate({Bounds{0}});
    m.outp_data.lops = true;
    m.outp_data.forq[0].rqtype = "BLK";
    m.outp_data.forq[0].oqr(2) = 0.1;
    m.outp_data.forq[0].ivtyp.allocate({Bounds{3}});
    m.outp_data.forq[0].ivtyp(3) = 4;
    m.m_bndspec.fbndfil[0].bfiled(20) = -1;
    m.m_bndspec.fbndfil[0].bsploc.allocate({Bounds{2}});
    m.m_bndspec.fbs.resize(2);
    m.m_bndspec.fbs[1].spparm(4) = 3.0F;
    m.m_bndspec.fbgp.resize(3);
    m.m_bndspec.fbgp[2].bgp(6) = 9;
    auto& obstacle = m.m_obsta.fobstac[0];
    obstacle.rftyp3 = 1;
    obstacle.trcf2d.allocate({Bounds{2}, Bounds{-1, 1}});
    obstacle.trcf2d(2, 1) = 0.25F;
    obstacle.igfrqd.allocate({Bounds{1}});
    store(m);
    model::Modules loaded;
    load(loaded);
    EXPECT_EQ(differences(m, loaded), std::vector<std::string>{});
}

TEST(ModulesBridge, DifferencesNameTheListNode) {
    model::Modules a;
    a.m_obsta.fobstac.resize(2);
    model::Modules b = a;
    b.outp_data.fops.emplace_back();
    b.m_obsta.fobstac[1].xcrp.allocate({Bounds{1}});
    const auto lines = differences(a, b);
    ASSERT_EQ(lines.size(), 2U);
    EXPECT_EQ(lines[0], "OUTP_DATA::FOPS: 1 vs 2 nodes");
    EXPECT_EQ(lines[1], "M_OBSTA::FOBSTAC[1]%XCRP: allocated no vs yes");
}

TEST(ModulesBridge, StoreThenLoadKeepsTheGridObjects) {
    using model::SwanGridobjects;
    model::Modules m;
    auto& grid = m.swangridobjects.gridobject;
    grid.vert_grid.allocate({Bounds{2}});
    auto& vert = grid.vert_grid(2);
    vert.noc = 3;
    vert.fullupdated = true;
    vert.atti(SwanGridobjects::vmarker) = 1;
    vert.attr(SwanGridobjects::verty) = 2.5F;
    vert.updated(10) = 7;
    vert.cell(10).nof = 4;
    vert.cell(10).geom(5).th2 = -0.0F;
    vert.cell(3).face(5).attr(8) = 1.25F;
    grid.cell_grid.allocate({Bounds{3}});
    grid.cell_grid(1).active = true;
    grid.cell_grid(3).geom(1).det = 0.5F;
    grid.cell_grid(3).geom(4).rdy1 = 3.0F;
    grid.cell_grid(2).face(4).atti(9) = -6;
    grid.cell_grid(2).atti(SwanGridobjects::cellv3) = 12;
    grid.cell_grid(2).attr(SwanGridobjects::cellccy) = 1.0F;
    grid.cell_grid(2).updated(5) = 2;
    store(m);
    model::Modules loaded;
    load(loaded);
    EXPECT_EQ(differences(m, loaded), std::vector<std::string>{});
    EXPECT_FALSE(loaded.swangridobjects.gridobject.face_grid.allocated());

    // Storing modules without a grid nullifies the reference's arrays.
    store(model::Modules{});
    load(loaded);
    EXPECT_FALSE(loaded.swangridobjects.gridobject.vert_grid.allocated());
    EXPECT_FALSE(loaded.swangridobjects.gridobject.cell_grid.allocated());
}

TEST(ModulesBridge, DifferencesNameTheGridElement) {
    model::Modules a;
    a.swangridobjects.gridobject.vert_grid.allocate({Bounds{2}});
    model::Modules b = a;
    b.swangridobjects.gridobject.vert_grid(2).cell(3).geom(4).th1 = 1.0F;
    b.swangridobjects.gridobject.face_grid.allocate({Bounds{1}});
    const auto lines = differences(a, b);
    ASSERT_EQ(lines.size(), 2U);
    EXPECT_EQ(lines[0],
              "SWANGRIDOBJECTS::GRIDOBJECT%VERT_GRID(2)%CELL(3)%GEOM(4)%TH1: 0 (0x0) vs 1 "
              "(0x3f800000)");
    EXPECT_EQ(lines[1], "SWANGRIDOBJECTS::GRIDOBJECT%FACE_GRID: not associated vs (1:1)");
}

}  // namespace
}  // namespace barracuda::differential
