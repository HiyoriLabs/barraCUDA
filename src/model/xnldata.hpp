#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The module variables of the exact quadruplets of G. van Vledder (XNL):
// M_XNLDATA (mod_xnl4v5.f90) and M_FILEIO (m_fileio.f90), in SWAN's order,
// with SWAN's names in lower case. Members start as Fortran static storage
// does: zero, false or NUL characters. modules.hpp makes them members of
// Modules.

#include "fortran/array.hpp"
#include "fortran/character.hpp"

namespace barracuda::model {

// MODULE M_XNLDATA
struct MXnldata {
    static constexpr int mq_stack = 10;

    fortran::Character<60> q_version{};
    fortran::Character<20> sub_name{};
    fortran::Character<20> qbase{};
    fortran::Character<20> qf_error{};

    int iufind{};
    int iscreen{};

    int luq_bqf{};
    int luq_cfg{};
    int luq_err{};
    int luq_fil{};
    int luq_grd{};
    int luq_int{};
    int luq_loc{};
    int luq_log{};
    int luq_prt{};
    int luq_trf{};
    int luq_tst{};
    int luq_txt{};
    int luq_t13{};

    float q_grav{};
    float qf_tail{};

    float qf_krat{};
    float qf_dmax{};
    float qf_frac{};

    int iq_compact{};
    int iq_cple{};
    int iq_disp{};
    int iq_dscale{};
    int iq_filt{};
    int iq_gauleg{};
    int iq_geom{};
    int iq_grid{};
    int iq_integ{};
    int iq_interp{};
    int iq_locus{};
    int iq_log{};
    int iq_lump{};
    int iq_make{};
    int iq_mod{};
    int iq_prt{};
    int iq_qrule{};
    int iq_search{};
    int iq_screen{};
    int iq_nsimp{};
    int iq_sym{};
    int iq_tail{};
    int iq_test{};
    int iq_trace{};
    int iq_trf{};
    int iq_t13{};
    int iq_xdia{};

    fortran::Character<13> aqname{};
    fortran::Character<13> bqname{};
    fortran::Character<13> lastquadfile{};
    fortran::Character<23> q_header{};
    fortran::Character<23> r_header{};
    bool lq_grid{};

    int nkq{};
    int naq{};
    int ncirc{};

    int ia_k1{};
    int ik_k1{};
    int ia_k3{};
    int ik_k3{};

    float fqmin{};
    float fqmax{};
    float q_sector{};
    float q_dstep{};

    int mlocus{};
    int nlocus0{};
    int nlocus1{};
    int klocus{};
    int nlocus{};
    int nlocusx{};

    float kqmin{};
    float kqmax{};
    float wk_max{};

    float k0x{};
    float k0y{};
    float dk0{};
    float krefx{};
    float krefy{};
    float k1x{};
    float k1y{};
    float k2x{};
    float k2y{};
    float k3x{};
    float k3y{};
    float k4x{};
    float k4y{};
    float px{};
    float py{};
    float pmag{};
    float pang{};
    float sang{};
    float xang{};
    float q{};
    float kmin_loc{};
    float kmax_loc{};
    float kmid{};
    float kmidx{};
    float kmidy{};
    float loc_crf{};
    float loc_area{};
    float loc_xz{};
    float loc_yz{};

    // The precomputed loci of the interaction grid (mkq, maq, klocus).
    fortran::Array<int, 2> quad_nloc;
    fortran::Array<int, 3> quad_ik2;
    fortran::Array<int, 3> quad_ia2;
    fortran::Array<int, 3> quad_ik4;
    fortran::Array<int, 3> quad_ia4;
    fortran::Array<float, 3> quad_w1k2;
    fortran::Array<float, 3> quad_w2k2;
    fortran::Array<float, 3> quad_w3k2;
    fortran::Array<float, 3> quad_w4k2;
    fortran::Array<float, 3> quad_w1k4;
    fortran::Array<float, 3> quad_w2k4;
    fortran::Array<float, 3> quad_w3k4;
    fortran::Array<float, 3> quad_w4k4;
    fortran::Array<float, 3> quad_zz;
    fortran::Array<float, 3> quad_t2;
    fortran::Array<float, 3> quad_t4;
    fortran::Array<float, 3> quad_sym;
    fortran::Array<float, 3> quad_jac;
    fortran::Array<float, 3> quad_cple;
    fortran::Array<float, 3> quad_ws;

    // The locus as computed (mlocus).
    fortran::Array<float, 1> x2_loc;
    fortran::Array<float, 1> y2_loc;
    fortran::Array<float, 1> z_loc;
    fortran::Array<float, 1> s_loc;
    fortran::Array<float, 1> x4_loc;
    fortran::Array<float, 1> y4_loc;
    fortran::Array<float, 1> ds_loc;
    fortran::Array<float, 1> jac_loc;
    fortran::Array<float, 1> cple_loc;
    fortran::Array<float, 1> sym_loc;

    fortran::Array<float, 1> k_pol;
    fortran::Array<float, 1> c_pol;
    fortran::Array<float, 1> a_pol;

    // The locus as modified (mlocus).
    fortran::Array<float, 1> x2_mod;
    fortran::Array<float, 1> y2_mod;
    fortran::Array<float, 1> x4_mod;
    fortran::Array<float, 1> y4_mod;
    fortran::Array<float, 1> z_mod;
    fortran::Array<float, 1> s_mod;
    fortran::Array<float, 1> ds_mod;
    fortran::Array<float, 1> jac_mod;
    fortran::Array<float, 1> cple_mod;
    fortran::Array<float, 1> sym_mod;

    fortran::Array<float, 1> k2m_mod;
    fortran::Array<float, 1> k2a_mod;
    fortran::Array<float, 1> k4m_mod;
    fortran::Array<float, 1> k4a_mod;

    // The results of Q_WEIGHT (mlocus).
    fortran::Array<float, 1> wk_k2;
    fortran::Array<float, 1> wk_k4;
    fortran::Array<float, 1> wa_k2;
    fortran::Array<float, 1> wa_k4;
    fortran::Array<float, 1> wt_k2;
    fortran::Array<float, 1> wt_k4;

    // A locus transformed from its reference locus (klocus).
    fortran::Array<int, 1> t_ik2;
    fortran::Array<int, 1> t_ia2;
    fortran::Array<int, 1> t_ik4;
    fortran::Array<int, 1> t_ia4;
    fortran::Array<float, 1> t_w1k2;
    fortran::Array<float, 1> t_w2k2;
    fortran::Array<float, 1> t_w3k2;
    fortran::Array<float, 1> t_w4k2;
    fortran::Array<float, 1> t_w1k4;
    fortran::Array<float, 1> t_w2k4;
    fortran::Array<float, 1> t_w3k4;
    fortran::Array<float, 1> t_w4k4;
    fortran::Array<float, 1> t_zz;
    fortran::Array<float, 1> t_tail2;
    fortran::Array<float, 1> t_tail4;
    fortran::Array<float, 1> t_sym;
    fortran::Array<float, 1> t_cple;
    fortran::Array<float, 1> t_jac;
    fortran::Array<float, 1> t_ws;

    // The reference locus (klocus).
    fortran::Array<int, 1> r_ik2;
    fortran::Array<int, 1> r_ia2;
    fortran::Array<int, 1> r_ik4;
    fortran::Array<int, 1> r_ia4;
    fortran::Array<float, 1> r_w1k2;
    fortran::Array<float, 1> r_w2k2;
    fortran::Array<float, 1> r_w3k2;
    fortran::Array<float, 1> r_w4k2;
    fortran::Array<float, 1> r_w1k4;
    fortran::Array<float, 1> r_w2k4;
    fortran::Array<float, 1> r_w3k4;
    fortran::Array<float, 1> r_w4k4;
    fortran::Array<float, 1> r_zz;
    fortran::Array<float, 1> r_jac;
    fortran::Array<float, 1> r_cple;
    fortran::Array<float, 1> r_sym;
    fortran::Array<float, 1> r_ws;
    fortran::Array<float, 1> r_tail2;
    fortran::Array<float, 1> r_tail4;

    fortran::Array<float, 1> dt13;

    // The extended wave numbers, from index 0 (0:nkq).
    fortran::Array<float, 1> q_xk;
    fortran::Array<float, 1> q_sk;
    float sk_max{};

    // The spectral grid (nkq, naq).
    fortran::Array<float, 1> q_k;
    fortran::Array<float, 1> q_dk;
    fortran::Array<float, 1> q_kpow;
    fortran::Array<float, 1> q_f;
    fortran::Array<float, 1> q_df;
    fortran::Array<float, 1> q_sig;
    fortran::Array<float, 1> q_dsig;
    fortran::Array<float, 1> q_cg;
    fortran::Array<float, 1> q_a;
    fortran::Array<float, 1> q_ad;
    fortran::Array<float, 2> a;
    fortran::Array<float, 2> nspec;
    fortran::Array<float, 1> nk1d;
    fortran::Array<float, 2> qnl;

    int id_facmax{};
    float q_dird1{};
    float q_dird2{};
    float q_depth{};
    float q_maxdepth{};
    float q_mindepth{};
    float q_lambda{};
    float q_scale{};

    float eps_q{};
    float eps_k{};
    float rel_k{};

    int iq_stack{};
    fortran::Fixed<fortran::Character<21>, mq_stack> cstack;

    float crf1{};

    int iaref{};
    int iamax{};
    int iaq1{};
    int iaq2{};
    int iag1{};
    int iag2{};
    float q_ang1{};
    float q_ang2{};
    float q_delta{};
    float q_deltad{};

    float q_ffac{};
    float q_kfac{};
    float qk_tail{};
    float ff_tail{};

    int iq_type{};
    int iq_err{};
    int iq_warn{};

    int mk_a{};
    int mk_b{};
    int ma_a{};
    int ma_b{};
};

// MODULE M_FILEIO
struct MFileio {
    static constexpr int i_print = 0;
    static constexpr int i_out = 6;

    int i_log{};
    int i_prt{};
    int i_tst{};

    int lu_err{};
    int lu_inp{};
    int lu_log{};
    int lu_prt{};
    int lu_tst{};

    fortran::Character<80> tempfile{};
};

}  // namespace barracuda::model
