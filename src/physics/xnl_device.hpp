#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets at a point, as a device computes them: SWINTFXNL,
// XNL_MAIN and Q_XNL4V4 with XNL_INIT's interaction grids read from the
// tables the host makes (model/xnl_view.hpp, xnl_tables.hpp) instead of
// M_XNLDATA, for the settings the CUDA backend admits: IQ_GRID 3, IQ_GEOM 0,
// IQ_INTERP 1, no search for the nearest grid and no output. They give
// SWINTFXNL's transfer rate bit for bit, but not DIAG, which SWINTFXNL
// drops, nor M_XNLDATA's scratch, which only output reads, and Q_STACK and
// Q_CHKCONS run only on the host. That makes the whole routine a device
// shortcut: the diagnostic image refuses QUAD 51 to 53.
//
// The lanes of a warp share the integration over the configurations of
// each pair (k1, a1) in SWAN's order: they compute T13 for every candidate
// k3 at once, after SWAN's filters, then add each to XNL(k3) and XNL(k1).
// Every element of XNL gets SWAN's updates in SWAN's order, each on one
// lane, which needs IQ_GRID 3: there, each candidate's k3 is an element of
// its own.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/xnl_view.hpp"

namespace barracuda::swan {

// The reference locus of the configuration k1 = (IK1, IA1), k3 = (IK3, IA3)
// of v's grids, IK1 /= IK3 or IA1 /= IA3, as Q_GETLOCUS finds it: its
// number KMEM - 1 + (AMEM - 1) * MKQ, the case ITRANS of its
// transformation and the shift IBETA of its directions.
struct XnlLocus {
    int locus = 0;
    int itrans = 0;
    int ibeta = 0;
};

BARRACUDA_HD XnlLocus xnl_locus(const model::XnlView& v, int ik1, int ia1, int ik3, int ia3);

// The directions T_IA2 and T_IA4 of a point of a reference locus with
// directions IA2 and IA4, transformed as Q_GETLOCUS does, before MOD
// brings them onto the circle.
BARRACUDA_HD void xnl_directions(const model::XnlView& v, const XnlLocus& l, int ia2, int ia4,
                                 int& t_ia2, int& t_ia4);

// XNL_MAIN's action density N(kx, ky) of the spectrum A(sigma, theta) at a
// point, aquad(NKQ, NAQ), on the spectral grid g of v at the depth q_depth:
// NSPEC(NKQ, NAQ), and the group velocities CG(NKQ) there.
BARRACUDA_HD void xnl_density(const model::XnlView& v, int g, const float* aquad_,
                              const float* sigma_, float q_depth, float* cg_, float* nspec_);

// T13 of the configuration k1 = (IK1, IA1), k3 = (IK3, IA3) on interaction
// grid klass of v, for the action density NSPEC(NKQ, NAQ): Q_T13V4's
// integral along the locus that Q_GETLOCUS transforms, without the diagonal
// terms. 0 when k1 = k3 or the locus has no points.
BARRACUDA_HD float xnl_t13(const model::XnlView& v, int klass, const float* nspec_, int ik1,
                           int ia1, int ik3, int ia3);

// SWINTFXNL's transfer rate at the point kcgrd(1), with SWINTFXNL's
// arguments, on the host, as a device computes it from v. A device runs it
// as SWINTFXNL's overload for the warp's model::Sweep (swintfxnl.hpp).
void xnl_point(model::Modules& m, fortran::Io& io, const model::XnlView& v, const float* aswan_,
               const float* sigma_, const float* dir_, int ndir, int nsig, int ngrid,
               const float* depth_, int iqtype, float* snl_, const int* kcgrd_, int icmax,
               int& ierror);

}  // namespace barracuda::swan
