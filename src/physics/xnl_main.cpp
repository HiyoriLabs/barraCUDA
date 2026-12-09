// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from mod_xnl4v5.f90: the computation of MODULE M_XNLDATA,
// XNL_INIT, XNL_MAIN, Q_XNL4V4, Q_T13V4, Q_GETLOCUS, Q_ADDTAIL, Q_DSCALE and
// Q_CHKCONS.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>

#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/m_fileio.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/serv_xnl4v5.hpp"
#include "physics/xnl_parts.hpp"

namespace barracuda::swan {

namespace {

using fortran::ArrayView;

// TRIM(QBASE)//suffix.
std::string qbase_file(const model::MXnldata& x, std::string_view suffix) {
    return std::string(x.qbase.trimmed()) + std::string(suffix);
}

}  // namespace

void xnl_init(model::Modules& m, fortran::Io& io, const float* sigma_, const float* dird_,
              int nsigma, int ndir, float pftail, float x_grav, const float* depth_, int ndepth,
              int iquad, int iqgrid, int iproc, int& ierror) {
    auto& x = m.m_xnldata;
    auto& f = m.m_fileio;
    const auto& c = m.m_constants;
    const ArrayView<const float, 1> sigma(sigma_, {nsigma});
    const ArrayView<const float, 1> dird(dird_, {ndir});
    const ArrayView<const float, 1> depth(depth_, {ndepth});
    int iuerr = 0;

    q_setversion(m);

    // The settings of the user.
    x.q_mindepth = c.trshdep;
    x.q_maxdepth = 2000.F;
    x.q_dstep = 0.1F;
    x.iscreen = 6;
    x.iufind = 1;

    ierror = 0;
    x.iq_stack = 0;
    x.qbase = "xnl4v5";
    x.qf_error = "xnl5_errors.txt";
    x.lastquadfile = "quad?????.bqf";

    // The physical quantities.
    x.q_grav = x_grav;
    x.qf_tail = pftail;
    x.iq_type = iquad;
    x.iq_prt = 0;
    x.iq_test = 0;
    x.iq_trace = 0;
    x.iq_log = 0;
    x.iq_grid = iqgrid;
    x.iq_screen = 0;

    // The statements after label 9999: delete the test files that are not
    // wanted.
    const auto finish = [&] {
        if (x.iq_integ == 0) {
            f.tempfile = qbase_file(x, ".int");
            z_fileio(m, io, f.tempfile.span(), "DF", x.iufind, x.luq_int, iuerr);
        }
        if (x.iq_test == 0) {
            f.tempfile = qbase_file(x, ".tst");
            z_fileio(m, io, f.tempfile.span(), "DF", x.iufind, x.luq_tst, iuerr);
        }
        if (x.iq_trf == 0) {
            f.tempfile = qbase_file(x, ".trf");
            z_fileio(m, io, f.tempfile.span(), "DF", x.iufind, x.luq_trf, iuerr);
        }
        if (x.iq_t13 == 0) {
            f.tempfile = qbase_file(x, ".t13");
            z_fileio(m, io, f.tempfile.span(), "DF", x.iufind, x.luq_t13, iuerr);
        }
    };

    // Check the input.
    if (x.iq_type < 1 || x.iq_type > 3) {
        ierror = 1;
        finish();
        return;
    }

    if (x.iq_grid < 1 || x.iq_grid > 3) {
        ierror = 2;
        finish();
        return;
    }

    // The size of the spectral grid.
    x.fqmin = sigma(1) / (4.F * c.pih);
    x.fqmax = sigma(nsigma) / (4.F * c.pih);
    x.nkq = nsigma;
    x.naq = ndir;

    // Whether the directions cover the full circle or a symmetric sector:
    // the step, compared with the gap between the first and last.
    const float dstep = dird(2) - dird(1);
    const float dgap = 180.F - std::abs(180.F - std::abs(dird(1) - dird(ndir)));

    if (x.iq_grid == 1 || x.iq_grid == 2) {
        // The gap equals the step on the full circle.
        if (std::abs(dstep - dgap) < 0.001F) {
            ierror = 31;
            io.write(x.iscreen, "(a,i4,2f10.2)")
                << "XNL_INIT iq_grid dstep dgap:" << x.iq_grid << dstep << dgap;
            finish();
            return;
        }

        // A sector grid must be symmetric around zero.
        if (std::abs(dird(1) + dird(ndir)) > 0.01F) {
            io.write(x.iscreen, "(a,i4,2f10.2)")
                << "XNL_INIT iq_grid dird(1) dird(n):" << x.iq_grid << dird(1) << dird(ndir);
            ierror = 32;
            finish();
            return;
        }
    }

    x.q_dird1 = dird(1);
    x.q_dird2 = dird(ndir);

    // The units of the files: fixed ones when IUFIND is 0, or searched for
    // when it is 1.
    if (x.iufind == 0) {
        x.luq_err = 103;
        x.luq_tst = 104;
        x.luq_int = 105;
        x.luq_log = 106;
        x.luq_prt = 107;
        x.luq_cfg = 108;
        x.luq_bqf = 109;
        x.luq_grd = 110;
        x.luq_txt = 111;
        x.luq_loc = 112;
        x.luq_trf = 113;
        x.luq_t13 = 114;
        x.luq_fil = 117;
    }

    // Delete an old error file.
    f.tempfile = qbase_file(x, ".err");
    z_fileio(m, io, f.tempfile.span(), "DF", x.iufind, x.luq_err, iuerr);
    if (iuerr != 0) {
        q_error(m, io, "e", "FILEIO", "Problem in deleting error file *.ERR");
        ierror = 4;
        finish();
        return;
    }

    // The new files, the log first.
    f.tempfile = qbase_file(x, ".log");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_log, iuerr);
    f.tempfile = qbase_file(x, ".prt");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_prt, iuerr);
    f.tempfile = qbase_file(x, ".tst");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_tst, iuerr);

    f.tempfile = qbase_file(x, ".int");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_int, iuerr);
    f.tempfile = qbase_file(x, ".trf");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_trf, iuerr);
    f.tempfile = qbase_file(x, ".t13");
    z_fileio(m, io, f.tempfile.span(), "UF", x.iufind, x.luq_t13, iuerr);

    io.write(x.luq_log, "(2a,i4)")
        << "XNL_INIT: " << qbase_file(x, ".log connected to :") << x.luq_log;
    io.write(x.luq_log, "(2a,i4)")
        << "XNL_INIT: " << qbase_file(x, ".prt connected to :") << x.luq_prt;
    io.write(x.luq_log, "(2a,i4)")
        << "XNL_INIT: " << qbase_file(x, ".tst connected to :") << x.luq_tst;

    io.write(x.luq_log, "(2a,i4)")
        << "XNL_INIT: " << qbase_file(x, ".int connected to :") << x.luq_int;
    io.write(x.luq_log, "(2a,i4)")
        << "XNL_INIT: " << qbase_file(x, ".trf connected to :") << x.luq_trf;
    io.write(x.luq_log, "(2a,i4)")
        << "XNL_INIT: " << qbase_file(x, ".t13 connected to :") << x.luq_t13;

    io.write(x.luq_prt, "(a)") << "---------------------------------------------------------------";
    io.write(x.luq_prt, "(a)") << x.q_version.trimmed();
    io.write(x.luq_prt, "(a)") << "Solution of Boltzmann integral using Webb/Resio/Tracy method";
    io.write(x.luq_prt, "(a)") << "---------------------------------------------------------------";
    io.write(x.luq_prt, "*");
    io.write(x.luq_prt, "(a)") << "Initialisation";
    io.write(x.luq_prt, "*");

    if (iproc >= 0) {
        io.write(x.luq_prt, "(a,i5)") << "(MPI) processor number:" << iproc;
    }

    // Settings from a file, a back door.
    q_setconfig(m, io, iquad);
    if (x.iq_err != 0) {
        ierror = 5;
        finish();
        return;
    }

    // Inconsistent settings.
    q_chkconfig(m, io);
    if (x.iq_err != 0) {
        ierror = 6;
        finish();
        return;
    }

    // The least number of points on a locus in the grid.
    x.klocus = x.nlocus0;
    if (x.iq_gauleg > 0) {
        x.klocus = std::min(x.iq_gauleg, x.klocus);
    }
    if (x.iq_lump > 0) {
        x.klocus = std::min(x.iq_lump, x.klocus);
    }

    // The summary of the settings.
    q_summary(m, io);

    q_allocate(m, io);

    // The interaction grid of each valid depth, which Q_CTRGRID makes or
    // reads.
    for (int idepth = 1; idepth <= ndepth; ++idepth) {
        x.q_depth = depth(idepth);

        if (x.iq_prt >= 1) {
            if (idepth == 1) {
                io.write(x.luq_prt, "(a,i4)") << "XNL_INIT: Number of depth values:" << ndepth;
            }
            io.write(x.luq_prt, "(i4,f10.2)") << idepth << depth(idepth);
        }

        if (iquad == 1 || iquad == 2) {
            x.q_depth = x.q_maxdepth;
        }

        if (x.q_depth < x.q_mindepth) {
            q_error(m, io, "w", "DEPTH", "Invalid depth");
            io.write(x.luq_err, "(a,e12.5,f10.2)")
                << "Incorrect depth & minimum:" << x.q_depth << x.q_mindepth;
        } else {
            int igrid = 0;
            q_init(m, io);
            q_ctrgrid(m, io, 2, igrid);
            if (x.iq_err != 0) {
                ierror = 7;
                finish();
                return;
            }
        }

        if (iquad == 1 && ndepth > 0) {
            io.write(x.luq_prt, "(a)") << "XNL_INIT: For deep water only one grid suffices";
            break;
        }
    }

    finish();
}

void xnl_main(model::Modules& m, fortran::Io& io, const float* aspec_, const float* sigma_,
              const float* angle_, int nsig, int ndir, float depth, int iquad, float* xnl_,
              float* diag_, int iproc, int& ierror) {
    auto& x = m.m_xnldata;
    const ArrayView<const float, 2> aspec(aspec_, {nsig, ndir});
    const ArrayView<float, 2> xnl(xnl_, {nsig, ndir});

    // SWAN also counts the calls in the SAVE variable I_QMAIN, which nothing
    // reads.
    x.iq_stack = 0;

    q_stack(m, io, "+xnl_main");

    if (x.iq_prt >= 1) {
        io.write(x.luq_prt, "*");
        io.write(x.luq_prt, "(a,i4,f16.3,i4)")
            << "XNL_MAIN: Input arguments: iquad depth iproc:" << iquad << depth << iproc;
    }

    // No errors yet, and the depth of the computation.
    x.iq_err = 0;
    x.q_depth = depth;

    if (iquad == 1 || iquad == 2) {
        x.q_depth = x.q_maxdepth;
    }

    // The statements after label 9999.
    const auto finish = [&] {
        ierror = x.iq_err;

        if (x.iq_log >= 1) {
            io.write(x.luq_log, "*");
            io.write(x.luq_log, "(a,i4)") << "XNL_MAIN: Number of warnings:" << x.iq_warn;
            io.write(x.luq_log, "(a,i4)") << "XNL_MAIN: Number of errors  :" << x.iq_err;
        }

        q_stack(m, io, "-xnl_main");
    };

    if (x.q_depth < x.q_mindepth) {
        for (int idir = 1; idir <= ndir; ++idir) {
            for (int isig = 1; isig <= nsig; ++isig) {
                xnl(isig, idir) = 0.F;
            }
        }
        q_error(m, io, "w", "DEPTH", "Zero transfer returned");
        finish();
        return;
    }

    if (iquad >= 1 && iquad <= 3) {
        // A = ASPEC, which reallocates A to ASPEC's shape.
        if (!x.a.allocated() || x.a.ubound(0) != nsig || x.a.ubound(1) != ndir) {
            x.a.allocate({nsig, ndir});
        }
        for (int idir = 1; idir <= ndir; ++idir) {
            for (int isig = 1; isig <= nsig; ++isig) {
                x.a(isig, idir) = aspec(isig, idir);
            }
        }
        q_xnl4v4(m, io, aspec_, sigma_, angle_, nsig, ndir, depth, xnl_, diag_, ierror);

        if (ierror != 0) {
            q_error(m, io, "e", "wrtvv", "Problem in Q_XNL4V4");
            finish();
            return;
        }

        // The parametric tail of the transfer rate and the diagonal term.
        if (x.iq_tail == 1) {
            q_addtail(m, io, xnl_, diag_, nsig, ndir, x.qf_tail);
        }

        // The WAM depth scaling.
        if (x.iq_dscale == 1) {
            float q_dfac = 0.F;
            q_dscale(m, io, aspec_, sigma_, angle_, nsig, ndir, depth, x.q_grav, q_dfac);

            for (int idir = 1; idir <= ndir; ++idir) {
                for (int isig = 1; isig <= nsig; ++isig) {
                    xnl(isig, idir) = xnl(isig, idir) * q_dfac;
                }
            }

            if (x.iq_prt >= 1) {
                io.write(x.luq_prt, "(a,f7.4)") << "XNL_MAIN depth scale factor:" << q_dfac;
            }
        }
    }

    // The conservation laws.
    float sum_e = 0.F;
    float sum_a = 0.F;
    float sum_mx = 0.F;
    float sum_my = 0.F;
    q_chkcons(m, io, xnl_, nsig, ndir, sum_e, sum_a, sum_mx, sum_my);

    if (x.iq_prt >= 1) {
        io.write(x.luq_prt, "(a)") << "XNL_MAIN: Conservation checks";
        io.write(x.luq_prt, "(a,4e13.5)")
            << "XNL_MAIN: E/A/MOMX/MOMY:" << sum_e << sum_a << sum_mx << sum_my;
    }

    finish();
}

// Q_ADDTAIL and Q_DSCALE stay out of line, as they were before their bodies
// moved to xnl_parts.hpp, so that Q_XNL4V4 and XNL_MAIN call them as before.
[[gnu::noinline]] void q_addtail(model::Modules& m, fortran::Io& io, float* xnl_, float* diag_,
                                 int nsig, int na, float pf_tail) {
    const auto& x = m.m_xnldata;
    detail::q_addtail_body<model::Modules, true>(m, io, x.ff_tail, x.q_sig.data(), xnl_, diag_,
                                                 nsig, na, pf_tail);
}

[[gnu::noinline]] void q_dscale(model::Modules& m, fortran::Io& io, const float* n_,
                                const float* sigma_, const float* angle_, int nsig, int nang,
                                float depth, float grav, float& q_dfac) {
    detail::q_dscale_body(m, io, n_, sigma_, angle_, nsig, nang, depth, grav, q_dfac);
}

void q_chkcons(model::Modules& m, fortran::Io& io, const float* xnl_, int nk, int ndir,
               float& sum_e, float& sum_a, float& sum_mx, float& sum_my) {
    const auto& x = m.m_xnldata;
    const ArrayView<const float, 2> xnl(xnl_, {nk, ndir});

    q_stack(m, io, "+q_chklaw");

    // The sums of energy, action and momentum, which should be zero.
    sum_a = 0.F;
    sum_e = 0.F;
    sum_mx = 0.F;
    sum_my = 0.F;

    for (int ik = 1; ik <= x.nkq; ++ik) {
        const float qq = x.q_delta * x.q_dk(ik);
        const float kk = x.q_k(ik);

        for (int ia = 1; ia <= x.naq; ++ia) {
            const float aa = xnl(ik, ia);
            const float ee = aa * x.q_sig(ik);
            const float momx = (aa * kk) * math::cos(x.q_a(ia));
            const float momy = (aa * kk) * math::sin(x.q_a(ia));

            sum_a = sum_a + (aa * qq);
            sum_e = sum_e + (ee * qq);
            sum_mx = sum_mx + (momx * qq);
            sum_my = sum_my + (momy * qq);
        }
    }

    q_stack(m, io, "-q_chklaw");
}

void q_xnl4v4(model::Modules& m, fortran::Io& io, const float* aspec_, const float* sigma_,
              const float* /*angle_*/, int nsig, int nang, float depth, float* xnl_, float* diag_,
              int& ierror) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;
    const ArrayView<const float, 2> aspec(aspec_, {nsig, nang});
    const ArrayView<const float, 1> sigma(sigma_, {nsig});
    const ArrayView<float, 2> xnl(xnl_, {nsig, nang});
    const ArrayView<float, 2> diag(diag_, {nsig, nang});
    // The group velocities that convert the spectrum and the transfer.
    fortran::Array<float, 1> cg({nsig});

    q_stack(m, io, "+q_xnl4v4");

    const auto finish = [&] { q_stack(m, io, "-q_xnl4v4"); };

    ierror = 0;
    for (int iang = 1; iang <= nang; ++iang) {
        for (int isig = 1; isig <= nsig; ++isig) {
            diag(isig, iang) = 0.F;
        }
    }

    if (x.iq_type == 3) {
        x.q_depth = depth;
    } else {
        x.q_depth = x.q_maxdepth;
    }

    // The basic grid of loci, in memory and in a file.
    if (x.iq_screen >= 1) {
        io.write(x.iscreen, "(a)") << "Q_XNL4V4: Checking interaction grid ";
    }
    if (x.iq_screen >= 1) {
        io.write(x.iscreen, "(a,2i4)")
            << "Q_XNL4V4: iq_search iq_type:" << x.iq_search << x.iq_type;
    }

    int igrid = 0;
    if (x.iq_search == 0 || x.iq_type != 3) {
        q_init(m, io);
        q_ctrgrid(m, io, 2, igrid);
        if (x.iq_err != 0) {
            ierror = 1;
            finish();
            return;
        }

        if (igrid != 0) {
            q_error(m, io, "e", "NOGRID", "No proper grid exists");
            ierror = 2;
            finish();
            return;
        }

        if (x.iq_make == 3) {
            q_error(m, io, "e", "MAKEGRID", "Only computation of grid");
            finish();
            return;
        }

        // No scale factor from a search of the nearest grid.
        x.q_scale = 1.F;
    } else {
        // The nearest valid grid and its WAM scale factor, only for
        // IQ_SEARCH 1 and IQ_TYPE 3.
        if (x.iq_screen > 0) {
            io.write(x.iscreen, "(a,f12.2)")
                << "Q_XNL4V4: Q_SEARCHGRID called with q_depth: " << x.q_depth;
        }
        q_searchgrid(m, io, depth, igrid);

        if (x.iq_screen > 0) {
            io.write(x.iscreen, "(a,f12.2)")
                << "Q_XNL4V4: Q_SEARCHGRID exited with q_depth: " << x.q_depth;
        }

        if (igrid != 0) {
            q_error(m, io, "e", "NOGRID", "No proper grid exists");
            ierror = 3;
            finish();
            return;
        }

        if (x.iq_err != 0) {
            finish();
            return;
        }
    }

    // The action density spectrum A(sigma,theta) as N(kx,ky).
    for (int ikq = 1; ikq <= x.nkq; ++ikq) {
        z_cmpcg(sigma(ikq), x.q_depth, x.q_grav, cg(ikq));
        for (int iaq = 1; iaq <= x.naq; ++iaq) {
            x.nspec(ikq, iaq) = (aspec(ikq, iaq) / x.q_k(ikq)) * cg(ikq);
        }
    }

    if (x.iq_test >= 1) {
        io.write(x.luq_tst, "(a)") << "NSPEC";
        for (int ikq = 1; ikq <= x.nkq; ++ikq) {
            auto write = io.write(x.luq_tst, "(100e12.4)");
            for (int iaq = 1; iaq <= x.naq; ++iaq) {
                write << x.nspec(ikq, iaq);
            }
        }
    }

    if (x.iq_integ == 2) {
        io.write(x.luq_int, "(2i4)") << x.nkq << x.naq;
        {
            auto write = io.write(x.luq_int, "(10f10.3)");
            for (int ik1 = 1; ik1 <= x.nkq; ++ik1) {
                write << x.q_k(ik1);
            }
        }
        auto write = io.write(x.luq_int, "(10f10.3)");
        for (int ia1 = 1; ia1 <= x.naq; ++ia1) {
            write << x.q_a(ia1) * c.rade;
        }
    }

    // The integration over all configurations.
    for (int iang = 1; iang <= nang; ++iang) {
        for (int isig = 1; isig <= nsig; ++isig) {
            xnl(isig, iang) = 0.F;
        }
    }
    const float qn_max = detail::maxval(x.nspec);

    for (int ik1 = 1; ik1 <= x.nkq; ++ik1) {
        if (x.iq_screen >= 1) {
            io.write(x.iscreen, "(a,2i4,e12.3)")
                << "Q_XNL4V4: k1 nk depth:" << ik1 << x.nkq << x.q_depth;
        }
        int jk3 = ik1;
        if (x.iq_sym == 0) {
            jk3 = 1;
        }

        // The part of the grid that Q_INIT selected.
        for (int ia1 = x.iaq1; ia1 <= x.iaq2; ++ia1) {
            const float qn1 = x.nspec(ik1, ia1);

            // Half the plane, and every direction.
            for (int ik3 = jk3; ik3 <= x.nkq; ++ik3) {
                for (int ia3 = 1; ia3 <= x.naq; ++ia3) {
                    const float qn3 = x.nspec(ik3, ia3);

                    if (x.iq_screen >= 3) {
                        io.write(x.iscreen, "(a,4i4)")
                            << "Q_XNL4V4: ik1 ia1 ik3 ia3:" << ik1 << ia1 << ik3 << ia3;
                    }

                    // The distances in wave number space.
                    const float a_dif =
                        180.F - std::abs(180.F - std::abs(x.q_ad(ia1) - x.q_ad(ia3)));
                    // mod_xnl4v5.f90:7587: maxss, Q_K(IK1)/Q_K(IK3) the source.
                    const float k_rat =
                        fortran::maxss(x.q_k(ik3) / x.q_k(ik1), x.q_k(ik1) / x.q_k(ik3));
                    // SWAN first sets QN_MIN to QF_FRAC*QN_MAX/(Q_K(IK3)/Q_K(1))**7.5,
                    // which gfortran drops as it is set again at once.
                    const float qn_min = (x.qf_frac * qn_max) * x.q_kpow(ik3);

                    // The filters: the directional difference, the ratio of
                    // the wave numbers and the action density.
                    const int ifil_dir = a_dif > x.qf_dmax ? 1 : 0;
                    const int ifil_krat = k_rat > x.qf_krat ? 1 : 0;
                    const int ifil_dens = qn1 < qn_min && qn3 < qn_min ? 1 : 0;

                    if ((ifil_dir == 0 && ifil_krat == 0 && ifil_dens == 0) || x.iq_filt == 0) {
                        // The integration along the locus.
                        float t13 = 0.F;
                        float diagk1 = 0.F;
                        float diagk3 = 0.F;
                        q_t13v4(m, io, ik1, ia1, ik3, ia3, t13, diagk1, diagk3);

                        if (x.iq_err != 0) {
                            ierror = 4;
                            finish();
                            return;
                        }

                        if (x.iq_t13 == 1) {
                            int idir1 = static_cast<int>(x.q_ad(ia1));
                            int idir3 = static_cast<int>(x.q_ad(ia3));
                            if (idir1 > 180) {
                                idir1 = idir1 - 360;
                            }
                            if (idir3 > 180) {
                                idir3 = idir3 - 360;
                            }
                            const int icx1 = (((idir1 / 15) - 1) * 20) + ik1;
                            const int icx3 = (((idir3 / 15) - 1) * 20) + ik3;
                            // mod_xnl4v5.f90:7652: maxss, 1.e-20 the source.
                            float xt13 = math::log10(fortran::maxss(std::abs(t13), 1.e-20F));
                            if (xt13 < -19.99F) {
                                xt13 = 0.F;
                            }
                            io.write(x.luq_t13, "(4i6,e13.5,2i6,f10.4)")
                                << ik1 << idir1 << ik3 << idir3 << t13 << icx1 << icx3 << xt13;
                        }

                        // The scale factor from a search of the nearest grid.
                        t13 = t13 * x.q_scale;
                        diagk1 = diagk1 * x.q_scale;
                        diagk3 = diagk3 * x.q_scale;

                        // The factor 2 of the symmetry, if used.
                        if (x.iq_sym == 1) {
                            t13 = 2.F * t13;
                            diagk1 = 2.F * diagk1;
                            diagk3 = 2.F * diagk3;
                        }

                        // The mirror image of the index.
                        int ja3 = ia3;
                        if (x.iq_grid == 1 && ia3 < x.iaref) {
                            ja3 = (x.naq - ia3) + 1;
                        }

                        xnl(ik1, ia1) =
                            xnl(ik1, ia1) + (((t13 * x.q_k(ik3)) * x.q_delta) * x.q_dk(ik3));
                        xnl(ik3, ja3) =
                            xnl(ik3, ja3) - (((t13 * x.q_k(ik1)) * x.q_delta) * x.q_dk(ik1));

                        // The diagonal term.
                        diag(ik1, ia1) =
                            diag(ik1, ia1) + (((diagk1 * x.q_k(ik3)) * x.q_delta) * x.q_dk(ik3));
                        diag(ik3, ja3) =
                            diag(ik3, ja3) - (((diagk3 * x.q_k(ik1)) * x.q_delta) * x.q_dk(ik1));
                    }
                }
            }
        }
    }

    // On a symmetric sector, the results copied to the other half.
    if (x.iq_grid == 1) {
        for (int ikq = 1; ikq <= x.nkq; ++ikq) {
            for (int iaq = x.iaref; iaq <= x.naq; ++iaq) {
                const int jaq = (x.naq + 1) - iaq;
                xnl(ikq, jaq) = xnl(ikq, iaq);
                diag(ikq, jaq) = diag(ikq, iaq);
            }
        }
    }

    if (x.iq_screen >= 2) {
        io.write(x.iscreen, "(a)") << "Q_XNL4V4: Main computation ended";
    }

    // The transfer from the (kx,ky) grid to the (sigma,theta) grid.
    for (int ikq = 1; ikq <= x.nkq; ++ikq) {
        const float jacobian = x.q_k(ikq) / cg(ikq);
        for (int iaq = 1; iaq <= x.naq; ++iaq) {
            xnl(ikq, iaq) = xnl(ikq, iaq) * jacobian;
        }
    }

    finish();
}

void q_t13v4(model::Modules& m, fortran::Io& io, int ik1, int ia1, int ik3, int ia3, float& t13,
             float& diagk1, float& diagk3) {
    auto& x = m.m_xnldata;
    const auto& c = m.m_constants;

    q_stack(m, io, "+q_t13v4");

    t13 = 0.F;
    diagk1 = 0.F;
    diagk3 = 0.F;

    const auto finish = [&] { q_stack(m, io, "-q_t13v4"); };

    if (x.iq_test >= 2) {
        io.write(x.luq_tst, "(a,4i3)") << "Q_T13V4: ik1,ia1 ik3 ia3:" << ik1 << ia1 << ik3 << ia3;
    }

    // Nothing when k1 = k3.
    if (ik1 == ik3 && ia1 == ia3) {
        finish();
        return;
    }

    // The locus, from a precomputed one in the database. SWAN leaves IFND
    // undefined when the locus has no points, and then reads only NLOCUSX.
    int ifnd = 0;
    q_getlocus(m, io, ik1, ia1, ik3, ia3, ifnd);
    if (x.iq_err != 0) {
        finish();
        return;
    }

    if (ifnd == 0 || x.nlocusx == 0) {
        t13 = 0.F;
        finish();
        return;
    }

    const float qn1 = x.nspec(ik1, ia1);
    const float qn3 = x.nspec(ik3, ia3);

    // P = n1.n3.(n2-n4) + n2.n4.(n1-n3), from their product and difference.
    const float qn13p = qn1 * qn3;
    const float qn13d = qn3 - qn1;

    // The test output of the integration.
    int jq_int = 0;

    if (ik1 >= x.mk_a && ik1 <= x.mk_b && ik3 >= x.mk_a && ik3 <= x.mk_b && x.iq_integ == 2) {
        jq_int = 1;
    }
    if (ia1 >= x.ma_a && ia1 <= x.ma_b && ia3 >= x.ma_a && ia3 <= x.ma_b && x.iq_integ == 2) {
        jq_int = 1;
    }

    if (jq_int == 1) {
        io.write(x.luq_int, "(a1,2i3.3,a1,2i3.3,a1)")
            << "(" << ik1 << ia1 << "-" << ik3 << ia3 << ")";
        io.write(x.luq_int, "(4f10.4)") << x.q_k(ik1) << x.q_ad(ia1) << x.q_k(ik3) << x.q_ad(ia3);
        io.write(x.luq_int, "(4f10.4)")
            << x.q_k(ik1) * math::cos(x.q_a(ia1)) << x.q_k(ik1) * math::sin(x.q_a(ia1))
            << x.q_k(ik3) * math::cos(x.q_a(ia3)) << x.q_k(ik3) * math::sin(x.q_a(ia3));
        io.write(x.luq_int, "(2i4)") << x.nlocusx << 19;
    }

    if (x.iq_interp == 2) {
        // The nearest bins.
        for (int iloc = 1; iloc <= x.nlocusx; ++iloc) {
            const int jk2 = x.t_ik2(iloc);
            const int ja2 = fortran::mod((x.t_ia2(iloc) - 1) + x.naq, x.naq) + 1;
            const int jk4 = x.t_ik4(iloc);
            const int ja4 = fortran::mod((x.t_ia4(iloc) - 1) + x.naq, x.naq) + 1;
            const float t2 = x.t_tail2(iloc);
            const float t4 = x.t_tail4(iloc);
            const float qn2 = x.nspec(jk2, ja2) * t2;
            const float qn4 = x.nspec(jk4, ja4) * t4;
            const float nprod = (qn13p * (qn4 - qn2)) + ((qn2 * qn4) * qn13d);
            const float rterm = x.t_zz(iloc);
            t13 = t13 + (nprod * rterm);

            // The diagonal terms.
            const float qd1 = (qn3 * (qn4 - qn2)) + ((qn2 * qn4) * qn3);
            const float qd3 = (qn1 * (qn4 - qn2)) - ((qn2 * qn4) * qn1);
            diagk1 = diagk1 + (qd1 * rterm);
            diagk3 = diagk3 + (qd3 * rterm);

            // The test output of the integration.
            x.dt13(iloc) = nprod * rterm;

            if (jq_int == 1 && x.iq_interp == 2) {
                io.write(x.luq_int, "(1x,i4,5f8.3,11e11.3,2f11.6)")
                    << iloc << x.q_k(jk2) << x.q_a(ja2) * c.rade << x.q_k(jk4)
                    << x.q_a(ja4) * c.rade << x.t_ws(iloc) << qn1 << qn2 << qn3 << qn4 << nprod
                    << x.t_cple(iloc) << x.t_jac(iloc) << x.t_sym(iloc) << x.t_zz(iloc)
                    << x.dt13(iloc) << t13 << t2 << t4;
            }
        }
        finish();
        return;
    }

    // The main loop along the locus, with bilinear interpolation:
    // w1 = (1-wk)(1-wa), w2 = wk(1-wa), w3 = (1-wk)wa and w4 = wk wa.
    for (int iloc = 1; iloc <= x.nlocusx; ++iloc) {
        const int jk2 = x.t_ik2(iloc);
        const int jk2p = std::min(jk2 + 1, x.nkq);
        int ja2 = fortran::mod((x.t_ia2(iloc) - 1) + x.naq, x.naq) + 1;
        int ja2p = fortran::mod(x.t_ia2(iloc) + x.naq, x.naq) + 1;

        const float t2 = x.t_tail2(iloc);

        // The limits of a sector grid.
        if (x.iq_grid < 3) {
            ja2 = std::max(ja2, 1);
            ja2 = std::min(ja2, x.naq);
            ja2p = std::max(ja2p, 1);
            ja2p = std::min(ja2p, x.naq);
        }

        const float qn2 =
            ((((x.t_w1k2(iloc) * x.nspec(jk2, ja2)) + (x.t_w2k2(iloc) * x.nspec(jk2p, ja2))) +
              (x.t_w3k2(iloc) * x.nspec(jk2, ja2p))) +
             (x.t_w4k2(iloc) * x.nspec(jk2p, ja2p))) *
            t2;

        const int jk4 = x.t_ik4(iloc);
        const int jk4p = std::min(jk4 + 1, x.nkq);
        int ja4 = fortran::mod((x.t_ia4(iloc) - 1) + x.naq, x.naq) + 1;
        int ja4p = fortran::mod(x.t_ia4(iloc) + x.naq, x.naq) + 1;

        const float t4 = x.t_tail4(iloc);

        // The limits of a sector grid, where the action density should in
        // fact be zero.
        if (x.iq_grid < 3) {
            ja4 = std::max(ja4, 1);
            ja4 = std::min(ja4, x.naq);
            ja4p = std::max(ja4p, 1);
            ja4p = std::min(ja4p, x.naq);
        }

        const float qn4 =
            ((((x.t_w1k4(iloc) * x.nspec(jk4, ja4)) + (x.t_w2k4(iloc) * x.nspec(jk4p, ja4))) +
              (x.t_w3k4(iloc) * x.nspec(jk4, ja4p))) +
             (x.t_w4k4(iloc) * x.nspec(jk4p, ja4p))) *
            t4;

        const float nprod = (qn13p * (qn4 - qn2)) + ((qn2 * qn4) * qn13d);
        const float rterm = x.t_zz(iloc);
        t13 = t13 + (rterm * nprod);

        x.dt13(iloc) = nprod * rterm;

        // The diagonal terms.
        const float qd1 = (qn3 * (qn4 - qn2)) - (qn2 * qn4);
        const float qd3 = (qn1 * (qn4 - qn2)) + (qn2 * qn4);
        diagk1 = diagk1 + (qd1 * rterm);
        diagk3 = diagk3 + (qd3 * rterm);

        // The test output of the integration, with the wave numbers along
        // the locus.
        if (jq_int == 1) {
            float wk = x.t_w2k2(iloc) + x.t_w4k2(iloc);
            float wa = x.t_w3k2(iloc) + x.t_w4k2(iloc);
            ja2 = fortran::mod((x.t_ia2(iloc) - 1) + x.naq, x.naq) + 1;
            const float vk2 = x.q_k(x.t_ik2(iloc)) + (wk * x.q_sk(x.t_ik2(iloc)));
            const float va2 = x.q_a(ja2) + (wa * x.q_delta);

            wk = x.t_w2k4(iloc) + x.t_w4k4(iloc);
            wa = x.t_w3k4(iloc) + x.t_w4k4(iloc);
            ja4 = fortran::mod((x.t_ia4(iloc) - 1) + x.naq, x.naq) + 1;
            const float vk4 = x.q_k(x.t_ik4(iloc)) + (wk * x.q_sk(x.t_ik4(iloc)));
            const float va4 = x.q_a(ja4) + (wa * x.q_delta);

            io.write(x.luq_int, "(1x,i4,5f8.3,11e12.4,2f11.6)")
                << iloc << vk2 << va2 * c.rade << vk4 << va4 * c.rade << x.t_ws(iloc) << qn1 << qn2
                << qn3 << qn4 << nprod << x.t_cple(iloc) << x.t_jac(iloc) << x.t_sym(iloc)
                << x.t_zz(iloc) << x.dt13(iloc) << t13 << t2 << t4;
        }
    }

    finish();
}

void q_getlocus(model::Modules& m, fortran::Io& io, int ik1, int ia1, int ik3, int ia3, int& ifnd) {
    auto& x = m.m_xnldata;

    q_stack(m, io, "+q_getlocus");

    const auto finish = [&] { q_stack(m, io, "-q_getlocus"); };

    int it1 = ia1;
    int it3 = ia3;

    const int imirror = 2 - x.iq_interp;

    // The least wave number index, and the difference of the indices.
    const int ikmin = std::min(ik1, ik3);
    const int ikdif = std::abs(ik1 - ik3);

    int jk1 = 0;
    int jk3 = 0;
    if (x.iq_geom == 0) {
        jk1 = std::min(ik1, ik3);
        jk3 = std::max(ik1, ik3);
    } else {
        // The index of k3 from that of the reference wave number.
        jk1 = 1;
        jk3 = ikdif + 1;
    }

    // The least direction of k1 and k3, and the difference of the indices.
    int itmin = std::min(it1, it3);
    int iadif = std::abs(it1 - it3);
    const int ja1 = 1;
    const int ja3 = iadif + x.iaref;

    if (x.iq_test >= 1) {
        io.write(x.luq_tst, "(a,6i4)") << "Q_GETLOCUS: it1,it3,itmin,iadif,ja1,ja3:" << it1 << it3
                                       << itmin << iadif << ja1 << ja3;
    }

    // On the full circle, the shortest difference of the indices, with
    // their periodicity.
    if (x.iq_grid == 3) {
        const int nhalf = x.naq / 2;
        if (iadif > nhalf) {
            if (it1 > nhalf) {
                it1 = it1 - x.naq;
            }
            if (it3 > nhalf) {
                it3 = it3 - x.naq;
            }
        }
        itmin = std::min(it1, it3);
        // SWAN also sets JA3 to IBDIF+1 here, which nothing reads.
        const int ibdif = (x.naq - std::abs(x.naq - (2 * std::abs(it1 - it3)))) / 2;
        iadif = ibdif;
    }

    // The index of the direction of the reference k3 in the grid.
    const int amem = iadif + 1;

    // The k-index of the reference wave number.
    int kmem = 0;
    if (x.iq_geom == 0) {
        kmem = ((jk3 - jk1) + 1) - ((((jk1 - (2 * x.nkq)) - 2) * (jk1 - 1)) / 2);
    } else {
        kmem = ikdif + 1;
    }

    if (x.iq_test >= 2) {
        io.write(x.luq_tst, "(a,6i5)")
            << "Q_GETLOCUS: ik1 ia1 ik3 ia3 kmem amem:" << ik1 << ia1 << ik3 << ia3 << kmem << amem;
    }

    // The index in memory.
    if (amem > x.iamax) {
        ifnd = 0;
        q_error(m, io, "e", "MEMORY", "Incorrect addres");
        io.write(x.luq_err, "(a,2i4)") << "Q_GETLOCUS: iamax,amem:" << x.iamax << amem;
        finish();
        return;
    }

    // The reference locus, with its number of points, compacted or not.
    const int nloc = x.quad_nloc(kmem, amem);
    if (x.iq_test >= 2) {
        io.write(x.luq_tst, "(a,i4)") << "Q_GETLOCUS: nloc:" << nloc;
    }
    x.nlocusx = nloc;

    // A short cut when no point of the locus contributes, since 27/8/2003.
    if (x.nlocusx == 0) {
        finish();
        return;
    }

    for (int i = 1; i <= nloc; ++i) {
        x.r_ik2(i) = x.quad_ik2(kmem, amem, i);
        x.r_ia2(i) = x.quad_ia2(kmem, amem, i);
        x.r_ik4(i) = x.quad_ik4(kmem, amem, i);
        x.r_ia4(i) = x.quad_ia4(kmem, amem, i);

        x.r_w1k2(i) = x.quad_w1k2(kmem, amem, i);
        x.r_w2k2(i) = x.quad_w2k2(kmem, amem, i);
        x.r_w3k2(i) = x.quad_w3k2(kmem, amem, i);
        x.r_w4k2(i) = x.quad_w4k2(kmem, amem, i);

        x.r_w1k4(i) = x.quad_w1k4(kmem, amem, i);
        x.r_w2k4(i) = x.quad_w2k4(kmem, amem, i);
        x.r_w3k4(i) = x.quad_w3k4(kmem, amem, i);
        x.r_w4k4(i) = x.quad_w4k4(kmem, amem, i);

        x.r_zz(i) = x.quad_zz(kmem, amem, i);

        x.r_tail2(i) = x.quad_t2(kmem, amem, i);
        x.r_tail4(i) = x.quad_t4(kmem, amem, i);

        x.r_jac(i) = x.quad_jac(kmem, amem, i);
        x.r_cple(i) = x.quad_cple(kmem, amem, i);
        x.r_sym(i) = x.quad_sym(kmem, amem, i);
        x.r_ws(i) = x.quad_ws(kmem, amem, i);
    }

    int kdif = ikmin - 1;
    float lambda = 0.F;
    if (x.iq_geom == 0) {
        lambda = 1.F;
        kdif = 0;
    } else {
        lambda = math::pow(x.q_kfac, static_cast<float>(ikmin) - 1.F);
    }

    const float j_lambda = 1.F / math::sqrt(lambda);
    const float c_lambda = fortran::powi<6>(lambda);

    // The transformation of the reference locus. In deep water with
    // geometric scaling, the logarithmic spacing of the wave numbers makes
    // that of the weights an addition or subtraction.
    int itrans = 0;
    int ibeta = 0;
    // T_IA... = IBETA + 2.*IAREF - R_IA... - IMIRROR, a REAL expression.
    const auto mirror = [&](int r_ia) {
        return static_cast<int>(((static_cast<float>(ibeta) + (2.F * static_cast<float>(x.iaref))) -
                                 static_cast<float>(r_ia)) -
                                static_cast<float>(imirror));
    };
    const auto same_weights = [&] {
        for (int i = 1; i <= nloc; ++i) {
            x.t_w1k2(i) = x.r_w1k2(i);
            x.t_w2k2(i) = x.r_w2k2(i);
            x.t_w3k2(i) = x.r_w3k2(i);
            x.t_w4k2(i) = x.r_w4k2(i);
            x.t_w1k4(i) = x.r_w1k4(i);
            x.t_w2k4(i) = x.r_w2k4(i);
            x.t_w3k4(i) = x.r_w3k4(i);
            x.t_w4k4(i) = x.r_w4k4(i);
        }
    };
    const auto swapped_weights = [&] {
        for (int i = 1; i <= nloc; ++i) {
            x.t_w1k2(i) = x.r_w3k2(i);
            x.t_w2k2(i) = x.r_w4k2(i);
            x.t_w3k2(i) = x.r_w1k2(i);
            x.t_w4k2(i) = x.r_w2k2(i);
            x.t_w1k4(i) = x.r_w3k4(i);
            x.t_w2k4(i) = x.r_w4k4(i);
            x.t_w3k4(i) = x.r_w1k4(i);
            x.t_w4k4(i) = x.r_w2k4(i);
        }
    };
    if (ik3 > ik1 && it3 >= it1) {
        itrans = 1;
        ibeta = itmin - x.iaref;
        for (int i = 1; i <= nloc; ++i) {
            x.t_ik2(i) = kdif + x.r_ik2(i);
            x.t_ik4(i) = kdif + x.r_ik4(i);
            x.t_ia2(i) = x.r_ia2(i) + ibeta;
            x.t_ia4(i) = x.r_ia4(i) + ibeta;
        }
        same_weights();
    } else if (ik3 > ik1 && it3 < it1) {
        itrans = 2;
        ibeta = static_cast<int>((x.q_ad(ia1) / x.q_deltad) + 0.01F);
        for (int i = 1; i <= nloc; ++i) {
            x.t_ik2(i) = kdif + x.r_ik2(i);
            x.t_ik4(i) = kdif + x.r_ik4(i);
            x.t_ia2(i) = mirror(x.r_ia2(i));
            x.t_ia4(i) = mirror(x.r_ia4(i));
        }
        swapped_weights();
    } else if (ik1 > ik3 && it3 >= it1) {
        itrans = 3;
        ibeta = static_cast<int>((x.q_ad(ia3) / x.q_deltad) + 0.01F);
        for (int i = 1; i <= nloc; ++i) {
            x.t_ik2(i) = kdif + x.r_ik4(i);
            x.t_ik4(i) = kdif + x.r_ik2(i);
            x.t_ia2(i) = mirror(x.r_ia4(i));
            x.t_ia4(i) = mirror(x.r_ia2(i));
        }
        swapped_weights();
    } else if (ik1 > ik3 && it1 > it3) {
        itrans = 4;
        ibeta = itmin - x.iaref;
        for (int i = 1; i <= nloc; ++i) {
            x.t_ik2(i) = kdif + x.r_ik4(i);
            x.t_ik4(i) = kdif + x.r_ik2(i);
            x.t_ia2(i) = ibeta + x.r_ia4(i);
            x.t_ia4(i) = ibeta + x.r_ia2(i);
        }
        same_weights();
    } else if (ik1 == ik3 && it3 > it1) {
        itrans = 5;
        ibeta = itmin - x.iaref;
        for (int i = 1; i <= nloc; ++i) {
            x.t_ik2(i) = kdif + x.r_ik2(i);
            x.t_ik4(i) = kdif + x.r_ik4(i);
            x.t_ia2(i) = x.r_ia2(i) + ibeta;
            x.t_ia4(i) = x.r_ia4(i) + ibeta;
        }
        same_weights();
    } else if (ik1 == ik3 && it1 > it3) {
        itrans = 6;
        ibeta = static_cast<int>((x.q_ad(ia1) / x.q_deltad) + 0.01F);
        for (int i = 1; i <= nloc; ++i) {
            x.t_ik2(i) = kdif + x.r_ik4(i);
            x.t_ik4(i) = kdif + x.r_ik2(i);
            x.t_ia2(i) = mirror(x.r_ia2(i));
            x.t_ia4(i) = mirror(x.r_ia4(i));
        }
        swapped_weights();
    }

    const float zz_lambda = (lambda * c_lambda) / j_lambda;
    for (int i = 1; i <= nloc; ++i) {
        x.t_zz(i) = zz_lambda * x.r_zz(i);

        x.t_tail2(i) = x.r_tail2(i);
        x.t_tail4(i) = x.r_tail4(i);

        x.t_ws(i) = x.r_ws(i);
        x.t_jac(i) = x.r_jac(i) * j_lambda;
        x.t_cple(i) = x.r_cple(i) * c_lambda;
        x.t_sym(i) = x.r_sym(i);
    }

    ifnd = 1;

    if (x.iq_trf >= 1 && (ik1 >= x.mk_a && ik1 <= x.mk_b) && (ik3 >= x.mk_a && ik3 <= x.mk_b)) {
        const int trf = x.luq_trf;
        io.write(trf, "(a)") << "! ik1 ia1 ik3 ia3";
        io.write(trf, "(a)") << "! k1x k1y k3x k3y";
        io.write(trf, "(a)") << "! itrans kmem amem kdif iaref ibeta imirror it1 it3";
        io.write(trf, "(a)") << "! lambda depth";
        io.write(trf, "(a)") << "! nlocus";
        io.write(trf, "(a)") << "! i r_ik2 r_ia2 r_w1k2 r_w2k2 r_w3k2 r_w4k2 t_zz k2xr k2yr (TRF1)";
        io.write(trf, "(a)") << "! i t_ik2 t_ia2 t_w1k2 t_w2k2 t_w3k2 t_w4k2 t_zz (TRF2)";
        io.write(trf, "(a)") << "! k2x k2y k4x k4y ds cple jac sym zz (TRF3)";

        io.write(trf, "(a1,2i3.3,a1,2i3.3,a1)") << "(" << ik1 << ia1 << "-" << ik3 << ia3 << ")";
        io.write(trf, "(4f10.4)") << x.q_k(ik1) * math::cos(x.q_a(ia1))
                                  << x.q_k(ik1) * math::sin(x.q_a(ia1))
                                  << x.q_k(ik3) * math::cos(x.q_a(ia3))
                                  << x.q_k(ik3) * math::sin(x.q_a(ia3));
        io.write(trf, "(9i5)") << itrans << kmem << amem << kdif << x.iaref << ibeta << imirror
                               << it1 << it3;
        io.write(trf, "(2f10.3)") << lambda << x.q_depth;

        // WHERE of the whole arrays, into the range 1 to NCIRC.
        for (fortran::Index i = 1; i <= x.t_ia2.ubound(); ++i) {
            if (x.t_ia2(i) < 1) {
                x.t_ia2(i) = x.t_ia2(i) + x.ncirc;
            }
        }
        for (fortran::Index i = 1; i <= x.t_ia2.ubound(); ++i) {
            if (x.t_ia2(i) > x.ncirc) {
                x.t_ia2(i) = x.t_ia2(i) - x.ncirc;
            }
        }
        for (fortran::Index i = 1; i <= x.t_ia4.ubound(); ++i) {
            if (x.t_ia4(i) < 1) {
                x.t_ia4(i) = x.t_ia4(i) + x.ncirc;
            }
        }
        for (fortran::Index i = 1; i <= x.t_ia4.ubound(); ++i) {
            if (x.t_ia4(i) > x.ncirc) {
                x.t_ia4(i) = x.t_ia4(i) - x.ncirc;
            }
        }
        if (x.iq_trf >= 2) {
            io.write(trf, "(a)") << "#TRF1#";
            io.write(trf, "(2i5)") << x.nlocusx << 10;
            for (int iloc = 1; iloc <= x.nlocusx; ++iloc) {
                const float wk = x.r_w2k2(iloc) + x.r_w4k2(iloc);
                const float wa = x.r_w3k2(iloc) + x.r_w4k2(iloc);
                const float vk = x.q_k(x.r_ik2(iloc)) + (wk * x.q_sk(x.r_ik2(iloc)));
                const int ja2r = fortran::mod((x.r_ia2(iloc) - 1) + x.naq, x.naq) + 1;
                const float va = x.q_a(ja2r) + (wa * x.q_delta);
                const float xr2 = vk * math::cos(va);
                const float yr2 = vk * math::sin(va);
                io.write(trf, "(3i6,4f10.4,e13.5,2f10.4)")
                    << iloc << x.r_ik2(iloc) << x.r_ia2(iloc) << x.r_w1k2(iloc) << x.r_w2k2(iloc)
                    << x.r_w3k2(iloc) << x.r_w4k2(iloc) << x.r_zz(iloc) << xr2 << yr2;
            }

            io.write(trf, "(a)") << "#TRF2#";
            io.write(trf, "(2i5)") << x.nlocusx << 8;
            for (int iloc = 1; iloc <= x.nlocusx; ++iloc) {
                io.write(trf, "(3i6,4f10.4,e13.5)")
                    << iloc << x.t_ik2(iloc) << x.t_ia2(iloc) << x.t_w1k2(iloc) << x.t_w2k2(iloc)
                    << x.t_w3k2(iloc) << x.t_w4k2(iloc) << x.t_zz(iloc);
            }
        }

        if (x.iq_trf >= 3) {
            io.write(trf, "(a)") << "#TRF3#";
            io.write(trf, "(2i5)") << x.nlocusx << 9;
            for (int iloc = 1; iloc <= x.nlocus; ++iloc) {
                float wk = x.t_w2k2(iloc) + x.t_w4k2(iloc);
                float wa = x.t_w3k2(iloc) + x.t_w4k2(iloc);
                float vk = x.q_k(x.t_ik2(iloc)) + (wk * x.q_sk(x.t_ik2(iloc)));
                float va = x.q_a(x.t_ia2(iloc)) + (wa * x.q_delta);
                const float xt2 = vk * math::cos(va);
                const float yt2 = vk * math::sin(va);

                wk = x.t_w2k4(iloc) + x.t_w4k4(iloc);
                wa = x.t_w3k4(iloc) + x.t_w4k4(iloc);
                vk = x.q_k(x.t_ik4(iloc)) + (wk * x.q_sk(x.t_ik4(iloc)));
                va = x.q_a(x.t_ia4(iloc)) + (wa * x.q_delta);
                const float xt4 = vk * math::cos(va);
                const float yt4 = vk * math::sin(va);
                io.write(trf, "(5f10.4,5e13.5)")
                    << xt2 << yt2 << xt4 << yt4 << x.t_ws(iloc) << x.t_cple(iloc) << x.t_jac(iloc)
                    << x.t_sym(iloc) << x.t_zz(iloc);
            }
        }
    }

    finish();
}

}  // namespace barracuda::swan
