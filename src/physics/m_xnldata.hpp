#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The procedures of MODULE M_XNLDATA (mod_xnl4v5.f90): the exact nonlinear
// quadruplet interactions of G. van Vledder, by the Webb/Resio/Tracy
// method, which SWAN computes for QUADRUPL 51, 52 and 53.
//
// XNL_INIT sets up the computation: it opens the files xnl4v5.log and
// xnl4v5.prt, reads settings from xnl4v5.cfg if that exists, and makes or
// reads the interaction grid of each water depth, the binary quadruplet
// files quadNNNNN.bqf. XNL_MAIN computes the transfer rate xnl and its
// diagonal term diag of an action density spectrum A(sigma, theta).
//
// The other procedures are their steps:
// - Q_SETVERSION, Q_SETCONFIG, Q_CHKCONFIG, Q_SUMMARY and Q_ALLOCATE: the
//   settings and the arrays;
// - Q_INIT, Q_CTRGRID, Q_SEARCHGRID and Q_MAKEGRID: the spectral grid and
//   the interaction grid of a depth, made or read from its BQF file;
// - Q_CMPLOCUS, Q_LOCPOS, Q_POLAR2, Q_LOC_W1W3, Q_MODIFY, Q_SYMMETRY,
//   Q_WEIGHT, Q_NEAREST and Q_CHKRES: the locus of each pair k1, k3, and the
//   interpolation weights of its points;
// - Q_XNL4V4, Q_T13V4 and Q_GETLOCUS: the integration over all pairs, along
//   loci transformed from those of the grid;
// - Q_ADDTAIL, Q_DSCALE and Q_CHKCONS: the parametric tail, the WAM depth
//   scaling and the conservation checks;
// - Q_STACK and Q_ERROR: the trace of calls, and the errors and warnings
//   written to xnl4v5.err;
// - X_COSK, X_CPLE, X_FLOCUS, X_JACOBIAN, X_DISPER, X_LOCUS1, X_LOCUS2,
//   XC_HH (with TANZ and COSZ) and XC_WEBB: the functions of the locus, the
//   dispersion relation and the coupling coefficients.
//
// An explicit-shape array argument is a pointer to its first element, and
// a CHARACTER argument a string_view.

#include <string_view>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void xnl_init(model::Modules& m, fortran::Io& io, const float* sigma_, const float* dird_,
              int nsigma, int ndir, float pftail, float x_grav, const float* depth_, int ndepth,
              int iquad, int iqgrid, int iproc, int& ierror);

void xnl_main(model::Modules& m, fortran::Io& io, const float* aspec_, const float* sigma_,
              const float* angle_, int nsig, int ndir, float depth, int iquad, float* xnl_,
              float* diag_, int iproc, int& ierror);

void q_addtail(model::Modules& m, fortran::Io& io, float* xnl_, float* diag_, int nsig, int na,
               float pf_tail);

void q_allocate(model::Modules& m, fortran::Io& io);

void q_chkconfig(model::Modules& m, fortran::Io& io);

void q_chkcons(model::Modules& m, fortran::Io& io, const float* xnl_, int nk, int ndir,
               float& sum_e, float& sum_a, float& sum_mx, float& sum_my);

void q_chkres(model::Modules& m, float k1x, float k1y, float k2x, float k2y, float k3x, float k3y,
              float k4x, float k4y, float dep, float& sum_kx, float& sum_ky, float& sum_w);

void q_cmplocus(model::Modules& m, fortran::Io& io, float& ka, float& kb, float& km, float& kw,
                float& loclen);

void q_ctrgrid(model::Modules& m, fortran::Io& io, int itask, int& igrid);

// The header of the binary quadruplet files of the settings in x, as
// Q_CTRGRID makes it, which the CUDA backend's admission shares.
fortran::Character<23> xnl_bqf_header(const model::MXnldata& x);

// The binary quadruplet file of a depth, as Q_CTRGRID names it: its name,
// the depth S_DEPTH whose grid it holds, and, for IQ_DISP 2, the codes IDEP
// and JDEP of the depth. IQ_DISP is 1 or 2. Q_CTRGRID and the CUDA backend's
// admission (xnl_tables.hpp) share it.
struct XnlBqfName {
    fortran::Character<13> name{};
    float s_depth = 0.F;
    int idep = 0;
    int jdep = 0;
};

XnlBqfName xnl_bqf_name(int iq_disp, float q_depth, float q_dstep, float q_maxdepth);

void q_dscale(model::Modules& m, fortran::Io& io, const float* n_, const float* sigma_,
              const float* angle_, int nsig, int nang, float depth, float grav, float& q_dfac);

void q_error(model::Modules& m, fortran::Io& io, std::string_view err_type,
             std::string_view err_name, std::string_view err_msg);

void q_getlocus(model::Modules& m, fortran::Io& io, int ik1, int ia1, int ik3, int ia3, int& ifnd);

void q_init(model::Modules& m, fortran::Io& io);

void q_locpos(model::Modules& m, fortran::Io& io, float& ka, float& kb, float& km, float& kw,
              float& loclen);

void q_makegrid(model::Modules& m, fortran::Io& io);

void q_modify(model::Modules& m, fortran::Io& io);

void q_nearest(model::Modules& m, fortran::Io& io, int& ik, int& ia, float& w1, float& w2,
               float& w3, float& w4);

void q_polar2(model::Modules& m, fortran::Io& io, float kmin, float kmax, float kx_beg,
              float ky_beg, float kx_end, float ky_end, float loclen, int& ierr);

void q_setconfig(model::Modules& m, fortran::Io& io, int iquad);

void q_searchgrid(model::Modules& m, fortran::Io& io, float depth, int& igrid);

void q_setversion(model::Modules& m);

void q_stack(model::Modules& m, fortran::Io& io, std::string_view mod_name);

void q_summary(model::Modules& m, fortran::Io& io);

void q_symmetry(model::Modules& m, fortran::Io& io, float k1x, float k1y, float k3x, float k3y,
                const float* k4x_, const float* k4y_, float* symfac_, int nloc);

void q_t13v4(model::Modules& m, fortran::Io& io, int ik1, int ia1, int ik3, int ia3, float& t13,
             float& diagk1, float& diagk3);

void q_weight(model::Modules& m, fortran::Io& io);

void q_loc_w1w3(float k1x, float k1y, float k3x, float k3y, int npts, float* k2x_, float* k2y_,
                float* k4x_, float* k4y_, float* s_);

void q_xnl4v4(model::Modules& m, fortran::Io& io, const float* aspec_, const float* sigma_,
              const float* angle_, int nsig, int nang, float depth, float* xnl_, float* diag_,
              int& ierror);

float x_cosk(const model::Modules& m, float k);

float x_cple(float k1x, float k1y, float k2x, float k2y, float k3x, float k3y, float k4x, float k4y,
             int iq_cple, float depth, float grav);

float x_flocus(const model::Modules& m, float kxx, float kyy);

float x_jacobian(const model::Modules& m, float x2, float y2, float x4, float y4);

float x_disper(const model::Modules& m, float k, float d);

float x_locus1(const model::Modules& m, float k2);

float x_locus2(const model::Modules& m, float lambda);

float xc_hh(float w1x0, float w1y0, float w2x0, float w2y0, float w3x0, float w3y0, float z4x,
            float z4y, float h);

float tanz(float x);

float cosz(float x);

float xc_webb(float k1x, float k1y, float k2x, float k2y, float k3x, float k3y, float k4x,
              float k4y, float grav);

}  // namespace barracuda::swan
