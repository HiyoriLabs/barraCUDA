#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets as the point routine of the device reads them
// (physics/xnl_device.hpp): views of read-only tables that the host makes
// after XNL_INIT (physics/xnl_tables.hpp), in place of M_XNLDATA, whose
// interaction grids SWAN reads or makes in its sweep.

#include <cstdint>
#include <type_traits>

#include "fortran/array.hpp"

namespace barracuda::model {

// The variables of M_XNLDATA that the point routine reads, as XNL_INIT
// leaves them. Not Q_SCALE: XNL_INIT leaves it 0, and Q_XNL4V4 sets it to
// 1 before it reads it.
struct XnlSettings {
    int nkq = 0;
    int naq = 0;
    int iaq1 = 0;
    int iaq2 = 0;
    int iaref = 0;
    int iamax = 0;
    int klocus = 0;
    int iq_type = 0;
    int iq_sym = 0;
    int iq_filt = 0;
    int iq_tail = 0;
    int iq_dscale = 0;
    float qf_krat = 0.F;
    float qf_dmax = 0.F;
    float qf_frac = 0.F;
    float ff_tail = 0.F;
    float qf_tail = 0.F;
    float q_grav = 0.F;
    float q_maxdepth = 0.F;
    float q_mindepth = 0.F;
    float q_delta = 0.F;
    float q_deltad = 0.F;
};

// A point of a locus of an interaction grid, what Q_GETLOCUS takes of it:
// QUAD_IK2, QUAD_IA2, QUAD_IK4 and QUAD_IA4, the weights QUAD_W1K2 to
// QUAD_W4K2 and QUAD_W1K4 to QUAD_W4K4, QUAD_ZZ, QUAD_T2 and QUAD_T4 at
// (KMEM, AMEM, ILOC). Not QUAD_JAC, QUAD_CPLE, QUAD_SYM and QUAD_WS, which
// only test output reads.
struct XnlLocusRecord {
    std::int32_t ik2 = 0;
    std::int32_t ia2 = 0;
    std::int32_t ik4 = 0;
    std::int32_t ia4 = 0;
    float w1k2 = 0.F;
    float w2k2 = 0.F;
    float w3k2 = 0.F;
    float w4k2 = 0.F;
    float w1k4 = 0.F;
    float w2k4 = 0.F;
    float w3k4 = 0.F;
    float w4k4 = 0.F;
    float zz = 0.F;
    float t2 = 0.F;
    float t4 = 0.F;
    float pad = 0.F;
};
static_assert(sizeof(XnlLocusRecord) == 64);

// The tables of a computation. Each class is an interaction grid, a BQF
// file's: its loci are numbered KMEM - 1 + (AMEM - 1) * MKQ from 0, like the
// elements of QUAD_NLOC(MKQ, MAQ), and the points of locus L of class C are
// records(offsets(L, C)) to records(offsets(L + 1, C) - 1), in ILOC's order.
// Each grid holds Q_K, Q_KPOW and Q_DK of a depth, as Q_INIT computes them.
// A point KC of the computational grid that may call SWINTFXNL has the class
// class_of_point(KC) and the grid grid_of_point(KC); another has 0 in both.
struct XnlView {
    XnlSettings s;
    // Q_SIG(NKQ) and Q_AD(NAQ), which no depth changes.
    fortran::ArrayView<const float, 1> q_sig;
    fortran::ArrayView<const float, 1> q_ad;
    // (3, NKQ, grids)
    fortran::ArrayView<const float, 3> grid;
    // (0:records - 1)
    fortran::ArrayView<const XnlLocusRecord, 1> records;
    // (0:loci, classes)
    fortran::ArrayView<const std::uint32_t, 2> offsets;
    // (MCGRD)
    fortran::ArrayView<const int, 1> class_of_point;
    fortran::ArrayView<const int, 1> grid_of_point;
};
static_assert(std::is_trivially_copyable_v<XnlView>);

}  // namespace barracuda::model
