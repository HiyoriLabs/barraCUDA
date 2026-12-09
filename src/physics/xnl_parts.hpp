#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What the exact quadruplets' port, XNL_MAIN (m_xnldata.hpp), shares with
// their point routine on a device (xnl_device.hpp): MAXVAL as gfortran
// expands it, and the bodies of Q_ADDTAIL and Q_DSCALE, templates on the
// module type M (docs/DEVELOPING.md, "The sweep on both backends"). With
// model::Modules they are SWAN's routines, the trace of Q_STACK and the
// TEST lines included. A device has none of those, and no DIAG.

#include <limits>
#include <type_traits>

#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/serv_xnl4v5.hpp"

namespace barracuda::swan::detail {

// MAXVAL of a REAL array, as gfortran 13 expands it inline: the scan starts
// at the first element not below -Inf, so leading NaNs are skipped and later
// ones never win; an array of NaNs gives NaN, an empty one -HUGE. The loop
// is the one Q_XNL4V4 had before, which keeps its host code.
template <typename A>
BARRACUDA_HD inline float maxval(const A& a) {
    float limit = -std::numeric_limits<float>::infinity();
    bool fast = false;
    for (fortran::Index i = 0; i < a.size(); ++i) {
        const float value = a.data()[i];
        if (fast) {
            if (value > limit) {
                limit = value;
            }
        } else if (value >= limit) {
            limit = value;
            fast = true;
        }
    }
    if (!fast) {
        limit = a.size() == 0 ? -std::numeric_limits<float>::max()
                              : std::numeric_limits<float>::quiet_NaN();
    }
    return limit;
}

// Q_ADDTAIL, with Q_INIT's radian frequencies q_sig and M_XNLDATA's FF_TAIL
// as arguments. With kDiag, XNL_MAIN's, it scales DIAG too.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M, bool kDiag>
BARRACUDA_HD void q_addtail_body(M& m, fortran::Io& io, float ff_tail, const float* q_sig_,
                                 float* xnl_, float* diag_, int nsig, int na, float pf_tail) {
    constexpr bool host = std::is_same_v<M, model::Modules>;
    static_assert(host || !kDiag, "only the host has DIAG");
    const fortran::ArrayView<const float, 1> q_sig(q_sig_, {nsig});
    const fortran::ArrayView<float, 2> xnl(xnl_, {nsig, na});
    [[maybe_unused]] const fortran::ArrayView<float, 2> diag(diag_, {nsig, na});

    // Device shortcut: Q_STACK's trace, here and below, and the TEST lines
    // run on the host only; the diagnostic image refuses QUAD 51 to 53.
    if constexpr (host) {
        q_stack(m, io, "+q_addtail");
    }

    // The bin where the parametric tail starts. SWAN leaves ISIG_TAIL
    // undefined when no frequency is below the threshold; -finit-local-zero
    // makes it zero.
    const float sig_tail = ff_tail * q_sig(nsig);
    int isig_tail = 0;
    for (int isig = 1; isig <= nsig; ++isig) {
        if (q_sig(isig) < sig_tail) {
            isig_tail = isig;
        }
    }

    fortran::Automatic<float, 1> xnl_tail({nsig}, 1.F);
    // Empty without DIAG.
    fortran::Automatic<float, 1> diag_tail({kDiag ? nsig : 0}, 1.F);

    // The tail factors.
    const float x_tail = (11.F + (3.F * pf_tail)) - 1.F;
    [[maybe_unused]] const float d_tail = (12.F + (2.F * pf_tail)) - 1.F;

    // Device shortcut: the TEST lines.
    if constexpr (host) {
        const auto& x = m.m_xnldata;
        if (x.iq_test >= 2) {
            io.write(x.iscreen, "(a,2i4,2f8.2)")
                << "Q_ADDTAIL nsig,isig_tail,qf_tail:" << nsig << isig_tail << pf_tail;
            io.write(x.iscreen, "(a,3f8.2)")
                << "Q_ADDTAIL qf_tail, x_tail d_tail:" << pf_tail << x_tail << d_tail;
        }
    }

    fortran::do_concurrent(isig_tail, nsig, [&](int isig) {
        xnl_tail(isig) = math::pow(q_sig(isig) / q_sig(isig_tail), x_tail);
        if constexpr (kDiag) {
            diag_tail(isig) = math::pow(q_sig(isig) / q_sig(isig_tail), d_tail);
        }
    });

    // The tail factors applied to the transfer rate and the diagonal term,
    // a frequency at a time: the first, ISIG_TAIL, before those that read it.
    for (int isig = isig_tail; isig <= nsig; ++isig) {
        fortran::do_concurrent(1, na, [&](int ia) {
            xnl(isig, ia) = xnl(isig_tail, ia) * xnl_tail(isig);
            if constexpr (kDiag) {
                diag(isig, ia) = diag(isig_tail, ia) * diag_tail(isig);
            }
        });
    }

    if constexpr (host) {
        q_stack(m, io, "-q_addtail");
    }
}

// Q_DSCALE.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void q_dscale_body(M& m, fortran::Io& io, const float* n_, const float* sigma_,
                                const float* angle_, int nsig, int nang, float depth, float grav,
                                float& q_dfac) {
    constexpr bool host = std::is_same_v<M, model::Modules>;
    const fortran::ArrayView<const float, 2> n(n_, {nsig, nang});
    const fortran::ArrayView<const float, 1> sigma(sigma_, {nsig});
    const fortran::ArrayView<const float, 1> angle(angle_, {nang});

    // Device shortcut: Q_STACK's trace, here and below, and the TEST line
    // run on the host only; the diagnostic image refuses QUAD 51 to 53.
    if constexpr (host) {
        q_stack(m, io, "+q_dscale");
    }

    // The steps of sigma, in radians, which Z_STEPS reads as it writes them.
    fortran::Automatic<float, 1> dsigma({nsig});
    fortran::on_one_lane([&] { z_steps(sigma_, dsigma.data(), nsig); });
    const float delta = angle(2) - angle(1);

    float sum0 = 0.F;
    float sumk = 0.F;

    // The sums of the total energy and of the wave number.
    for (int isig = 1; isig <= nsig; ++isig) {
        const float w = sigma(isig);
        const float kk = z_wnumb(w, depth, grav);
        const float sqkk = math::sqrt(kk);
        for (int iang = 1; iang <= nang; ++iang) {
            const float dnn = (n(isig, iang) * dsigma(isig)) * delta;
            sum0 = sum0 + dnn;
            sumk = sumk + ((1.F / sqkk) * dnn);
        }
    }

    // The mean wave number and the scale factor of the WAM approximation.
    if (sum0 > 0.F) {
        const float ratio = sum0 / sumk;
        const float kms = ratio * ratio;
        // mod_xnl4v5.f90:2814: maxss, 0.5 the source.
        const float kd = fortran::maxss((0.75F * kms) * depth, 0.5F);
        q_dfac =
            1.F + (((5.5F / kd) * (1.F - ((5.F / 6.F) * kd))) * math::exp(-((5.F / 4.F) * kd)));
        // Device shortcut: the TEST line.
        if constexpr (host) {
            const auto& x = m.m_xnldata;
            if (x.iq_test >= 1) {
                io.write(x.luq_tst, "(a,3f10.4)")
                    << "Q_DSCALE kms,kd,q_dfac:" << kms << kd << q_dfac;
            }
        }
    } else {
        q_dfac = 1.F;
    }

    if constexpr (host) {
        q_stack(m, io, "-q_dscale");
    }
}

}  // namespace barracuda::swan::detail
