// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets at a point on a device, from mod_xnl4v5.f90 and
// swancom4.f: SWINTFXNL, XNL_MAIN, Q_XNL4V4, Q_T13V4 and Q_GETLOCUS
// (xnl_main.cpp, swintfxnl.cpp), on the tables of xnl_tables.hpp.

#include "physics/xnl_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/serv_xnl4v5.hpp"
#include "physics/swintfxnl.hpp"
#include "physics/xnl_parts.hpp"

namespace barracuda::swan {

namespace {

// A branch that the CUDA backend's admission keeps every run from, such as
// a depth below the minimum, which SWAN answers with a warning in its error
// file: a stop.
[[noreturn]] BARRACUDA_HD void refused(const char* what) {
#ifdef __CUDA_ARCH__
    (void)what;
    __trap();
    __builtin_unreachable();
#else
    (void)std::fprintf(stderr, "barracuda: the exact quadruplets on the device: %s\n", what);
    std::abort();
#endif
}

// The point routine for the module type M: model::Sweep on a device, and
// model::Modules on the host, for tests. nvcc makes no device code of the
// host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void xnl_point_body(M& m, fortran::Io& io, const model::XnlView& v,
                                 const float* aswan_, const float* sigma_, const float* dir_,
                                 int ndir, int nsig, int ngrid, const float* depth_, int iqtype,
                                 float* snl_, const int* kcgrd_, int icmax, int& ierror) {
    const fortran::ArrayView<const float, 3> aswan(aswan_, {ndir, nsig, ngrid});
    const fortran::ArrayView<const float, 1> depth(depth_, {ngrid});
    const fortran::ArrayView<float, 3> snl(snl_, {ndir, nsig, ngrid});
    const fortran::ArrayView<const int, 1> kcgrd(kcgrd_, {icmax});
    const model::XnlSettings& s = v.s;

    // SWINTFXNL.
    ierror = 0;
    const int igrid = kcgrd(1);
    fortran::do_concurrent(1, ndir, 1, nsig,
                           [&](int idir, int isig) { snl(idir, isig, igrid) = 0.F; });
    if (iqtype != 51 && iqtype != 52 && iqtype != 53) {
        ierror = 1;
        return;
    }
    const int iquad = iqtype - 50;

    // XNL_MAIN and Q_XNL4V4: the depth of the spectral grid, the point's or
    // deep water's.
    float q_depth = depth(igrid);
    if (iquad == 1 || iquad == 2) {
        q_depth = s.q_maxdepth;
    }
    if (q_depth < s.q_mindepth) {
        refused("a depth below the minimum");
    }
    const int klass = v.class_of_point(igrid);
    const int g = v.grid_of_point(igrid);
    if (klass < 1 || g < 1) {
        refused("a point without an interaction grid");
    }
    const auto q_k = [&](int ik) { return v.grid(1, ik, g); };
    const auto q_kpow = [&](int ik) { return v.grid(2, ik, g); };
    const auto q_dk = [&](int ik) { return v.grid(3, ik, g); };

    fortran::Automatic<float, 2> aquad({nsig, ndir});
    fortran::do_concurrent(1, nsig, 1, ndir, [&](int isig, int idir) {
        aquad(isig, idir) = aswan(idir, isig, igrid);
    });
    fortran::Automatic<float, 2> xnl({nsig, ndir});

    // The action density spectrum A(sigma,theta) as N(kx,ky).
    fortran::Automatic<float, 1> cg({s.nkq});
    fortran::Automatic<float, 2> nspec({s.nkq, s.naq});
    xnl_density(v, g, aquad.data(), sigma_, q_depth, cg.data(), nspec.data());
    const float qn_max = detail::maxval(nspec);

    // The integration over all configurations, a pair (k1, a1) at a time.
    {
        const int nlanes = fortran::lanes();
        const int ncand_max = s.nkq * s.naq;
        // A candidate's T13, whether it passed SWAN's filters, the passing
        // candidates of each lane's chunk, and how many.
        fortran::Automatic<float, 1> t({fortran::Bounds(0, ncand_max - 1)});
        fortran::Automatic<int, 1> pass({fortran::Bounds(0, ncand_max - 1)});
        fortran::Automatic<int, 1> list({fortran::Bounds(0, ncand_max - 1)});
        fortran::Automatic<int, 1> count({fortran::Bounds(0, nlanes - 1)});

        for (int ik1 = 1; ik1 <= s.nkq; ++ik1) {
            int jk3 = ik1;
            if (s.iq_sym == 0) {
                jk3 = 1;
            }
            for (int ia1 = s.iaq1; ia1 <= s.iaq2; ++ia1) {
                const float qn1 = nspec(ik1, ia1);
                // The candidates k3, (IK3 - JK3) * NAQ + IA3 - 1 in SWAN's
                // order, and k1 itself among them.
                const int ncand = ((s.nkq - jk3) + 1) * s.naq;
                const int self = ((ik1 - jk3) * s.naq) + (ia1 - 1);

                fortran::do_concurrent(0, ncand - 1, [&](int c) {
                    const int ik3 = jk3 + (c / s.naq);
                    const int ia3 = (c % s.naq) + 1;
                    const float qn3 = nspec(ik3, ia3);

                    // The distances in wave number space.
                    const float a_dif =
                        180.F - std::abs(180.F - std::abs(v.q_ad(ia1) - v.q_ad(ia3)));
                    // mod_xnl4v5.f90:7587: maxss, Q_K(IK1)/Q_K(IK3) the source.
                    const float k_rat = fortran::maxss(q_k(ik3) / q_k(ik1), q_k(ik1) / q_k(ik3));
                    const float qn_min = (s.qf_frac * qn_max) * q_kpow(ik3);

                    // The filters: the directional difference, the ratio of
                    // the wave numbers and the action density.
                    const int ifil_dir = a_dif > s.qf_dmax ? 1 : 0;
                    const int ifil_krat = k_rat > s.qf_krat ? 1 : 0;
                    const int ifil_dens = qn1 < qn_min && qn3 < qn_min ? 1 : 0;

                    if ((ifil_dir == 0 && ifil_krat == 0 && ifil_dens == 0) || s.iq_filt == 0) {
                        float t13 = xnl_t13(v, klass, nspec.data(), ik1, ia1, ik3, ia3);
                        // Q_SCALE, which Q_XNL4V4 sets to 1 without a search
                        // of the nearest grid.
                        t13 = t13 * 1.F;
                        // The factor 2 of the symmetry, if used.
                        if (s.iq_sym == 1) {
                            t13 = 2.F * t13;
                        }
                        t(c) = t13;
                        pass(c) = 1;
                    } else {
                        pass(c) = 0;
                    }
                });

                // Each lane lists the passing candidates of its chunk, in
                // order.
                const int chunk = (ncand + nlanes - 1) / nlanes;
                fortran::do_concurrent(0, nlanes - 1, [&](int k) {
                    const int first = k * chunk;
                    const int last = std::min(first + chunk, ncand) - 1;
                    int n = 0;
                    for (int c = first; c <= last; ++c) {
                        if (pass(c) != 0) {
                            list(first + n) = c;
                            n = n + 1;
                        }
                    }
                    count(k) = n;
                });

                // Each k3 but k1 itself loses its share, an element of its
                // own: with IQ_GRID 3, JA3 is IA3.
                fortran::do_concurrent(0, ncand - 1, [&](int at) {
                    const int k = at / chunk;
                    if (at - (k * chunk) < count(k)) {
                        const int c = list(at);
                        if (c != self) {
                            const int ik3 = jk3 + (c / s.naq);
                            const int ia3 = (c % s.naq) + 1;
                            xnl(ik3, ia3) =
                                xnl(ik3, ia3) - (((t(c) * q_k(ik1)) * s.q_delta) * q_dk(ik1));
                        }
                    }
                });

                // k1 gains the shares, one after another in SWAN's order, and
                // loses its own right after it gains it.
                fortran::on_one_lane([&] {
                    for (int k = 0; k < nlanes; ++k) {
                        for (int i = 0; i < count(k); ++i) {
                            const int c = list((k * chunk) + i);
                            const int ik3 = jk3 + (c / s.naq);
                            xnl(ik1, ia1) =
                                xnl(ik1, ia1) + (((t(c) * q_k(ik3)) * s.q_delta) * q_dk(ik3));
                            if (c == self) {
                                xnl(ik1, ia1) =
                                    xnl(ik1, ia1) - (((t(c) * q_k(ik1)) * s.q_delta) * q_dk(ik1));
                            }
                        }
                    }
                });
            }
        }
    }

    // The transfer from the (kx,ky) grid to the (sigma,theta) grid.
    fortran::do_concurrent(1, s.nkq, 1, s.naq, [&](int ikq, int iaq) {
        xnl(ikq, iaq) = xnl(ikq, iaq) * (q_k(ikq) / cg(ikq));
    });

    // XNL_MAIN: the parametric tail, and the WAM depth scaling at the
    // point's depth.
    if (s.iq_tail == 1) {
        detail::q_addtail_body<M, false>(m, io, s.ff_tail, v.q_sig.data(), xnl.data(), nullptr,
                                         nsig, ndir, s.qf_tail);
    }
    if (s.iq_dscale == 1) {
        float q_dfac = 0.F;
        detail::q_dscale_body(m, io, aquad.data(), sigma_, dir_, nsig, ndir, depth(igrid), s.q_grav,
                              q_dfac);
        fortran::do_concurrent(1, nsig, 1, ndir, [&](int isig, int idir) {
            xnl(isig, idir) = xnl(isig, idir) * q_dfac;
        });
    }

    // SWINTFXNL: the transfer rate in SWAN's order of indices.
    fortran::do_concurrent(1, ndir, 1, nsig,
                           [&](int idir, int isig) { snl(idir, isig, igrid) = xnl(isig, idir); });
}

}  // namespace

BARRACUDA_HD XnlLocus xnl_locus(const model::XnlView& v, int ik1, int ia1, int ik3, int ia3) {
    // Q_GETLOCUS, with IQ_GEOM 0 and IQ_GRID 3: the least wave number index,
    // and the indices of the directions.
    const model::XnlSettings& s = v.s;
    const int nkq = s.nkq;
    const int naq = s.naq;
    int it1 = ia1;
    int it3 = ia3;
    const int jk1 = std::min(ik1, ik3);
    const int jk3 = std::max(ik1, ik3);

    // On the full circle, the shortest difference of the indices, with
    // their periodicity.
    const int nhalf = naq / 2;
    if (std::abs(it1 - it3) > nhalf) {
        if (it1 > nhalf) {
            it1 = it1 - naq;
        }
        if (it3 > nhalf) {
            it3 = it3 - naq;
        }
    }
    const int itmin = std::min(it1, it3);
    const int iadif = (naq - std::abs(naq - (2 * std::abs(it1 - it3)))) / 2;

    // The reference locus in memory.
    const int amem = iadif + 1;
    const int kmem = ((jk3 - jk1) + 1) - ((((jk1 - (2 * nkq)) - 2) * (jk1 - 1)) / 2);
    if (amem > s.iamax) {
        refused("a locus beyond IAMAX");
    }
    XnlLocus l;
    l.locus = (kmem - 1) + ((amem - 1) * ((nkq * (nkq + 1)) / 2));

    // The transformation of the reference locus.
    if (ik3 > ik1 && it3 >= it1) {
        l.itrans = 1;
        l.ibeta = itmin - s.iaref;
    } else if (ik3 > ik1 && it3 < it1) {
        l.itrans = 2;
        l.ibeta = static_cast<int>((v.q_ad(ia1) / s.q_deltad) + 0.01F);
    } else if (ik1 > ik3 && it3 >= it1) {
        l.itrans = 3;
        l.ibeta = static_cast<int>((v.q_ad(ia3) / s.q_deltad) + 0.01F);
    } else if (ik1 > ik3 && it1 > it3) {
        l.itrans = 4;
        l.ibeta = itmin - s.iaref;
    } else if (ik1 == ik3 && it3 > it1) {
        l.itrans = 5;
        l.ibeta = itmin - s.iaref;
    } else {
        l.itrans = 6;
        l.ibeta = static_cast<int>((v.q_ad(ia1) / s.q_deltad) + 0.01F);
    }
    return l;
}

BARRACUDA_HD void xnl_directions(const model::XnlView& v, const XnlLocus& l, int ia2, int ia4,
                                 int& t_ia2, int& t_ia4) {
    // IBETA + 2.*IAREF - R_IA... - IMIRROR, a REAL expression, with IMIRROR
    // 2 - IQ_INTERP.
    const int imirror = 1;
    const auto mirror = [&](int r_ia) {
        return static_cast<int>(
            ((static_cast<float>(l.ibeta) + (2.F * static_cast<float>(v.s.iaref))) -
             static_cast<float>(r_ia)) -
            static_cast<float>(imirror));
    };
    if (l.itrans == 1 || l.itrans == 5) {
        t_ia2 = ia2 + l.ibeta;
        t_ia4 = ia4 + l.ibeta;
    } else if (l.itrans == 2 || l.itrans == 6) {
        t_ia2 = mirror(ia2);
        t_ia4 = mirror(ia4);
    } else if (l.itrans == 3) {
        t_ia2 = mirror(ia4);
        t_ia4 = mirror(ia2);
    } else {
        t_ia2 = l.ibeta + ia4;
        t_ia4 = l.ibeta + ia2;
    }
}

BARRACUDA_HD void xnl_density(const model::XnlView& v, int g, const float* aquad_,
                              const float* sigma_, float q_depth, float* cg_, float* nspec_) {
    const model::XnlSettings& s = v.s;
    const fortran::ArrayView<const float, 2> aquad(aquad_, {s.nkq, s.naq});
    const fortran::ArrayView<const float, 1> sigma(sigma_, {s.nkq});
    const fortran::ArrayView<float, 1> cg(cg_, {s.nkq});
    const fortran::ArrayView<float, 2> nspec(nspec_, {s.nkq, s.naq});
    fortran::do_concurrent(1, s.nkq,
                           [&](int ikq) { z_cmpcg(sigma(ikq), q_depth, s.q_grav, cg(ikq)); });
    fortran::do_concurrent(1, s.nkq, 1, s.naq, [&](int ikq, int iaq) {
        nspec(ikq, iaq) = (aquad(ikq, iaq) / v.grid(1, ikq, g)) * cg(ikq);
    });
}

BARRACUDA_HD float xnl_t13(const model::XnlView& v, int klass, const float* nspec_, int ik1,
                           int ia1, int ik3, int ia3) {
    const int nkq = v.s.nkq;
    const int naq = v.s.naq;
    const fortran::ArrayView<const float, 2> nspec(nspec_, {nkq, naq});

    // Q_T13V4: nothing when k1 = k3.
    if (ik1 == ik3 && ia1 == ia3) {
        return 0.F;
    }

    // The locus, from a precomputed one, and nothing when it has no points.
    const XnlLocus l = xnl_locus(v, ik1, ia1, ik3, ia3);
    const std::uint32_t first = v.offsets(l.locus, klass);
    const std::uint32_t last = v.offsets(l.locus + 1, klass);
    if (first == last) {
        return 0.F;
    }

    // Without geometric scaling, LAMBDA is 1 and KDIF 0.
    const float lambda = 1.F;
    const float j_lambda = 1.F / math::sqrt(lambda);
    const float c_lambda = fortran::powi<6>(lambda);
    const float zz_lambda = (lambda * c_lambda) / j_lambda;
    // Where k1 and k3 swap, k2's points are the reference's k4, and a mirror
    // image swaps the weights wa and 1-wa:
    // w1 = (1-wk)(1-wa), w2 = wk(1-wa), w3 = (1-wk)wa and w4 = wk wa.
    const bool swap_k = l.itrans == 3 || l.itrans == 4 || l.itrans == 6;
    const bool swap_w = l.itrans == 2 || l.itrans == 3 || l.itrans == 6;

    // Q_T13V4's integral along the locus, with bilinear interpolation.
    const float qn1 = nspec(ik1, ia1);
    const float qn3 = nspec(ik3, ia3);
    const float qn13p = qn1 * qn3;
    const float qn13d = qn3 - qn1;
    float t13 = 0.F;
    for (std::uint32_t r = first; r < last; ++r) {
        const model::XnlLocusRecord& p = v.records(r);
        const int t_ik2 = swap_k ? p.ik4 : p.ik2;
        const int t_ik4 = swap_k ? p.ik2 : p.ik4;
        int t_ia2 = 0;
        int t_ia4 = 0;
        xnl_directions(v, l, p.ia2, p.ia4, t_ia2, t_ia4);
        const float w1k2 = swap_w ? p.w3k2 : p.w1k2;
        const float w2k2 = swap_w ? p.w4k2 : p.w2k2;
        const float w3k2 = swap_w ? p.w1k2 : p.w3k2;
        const float w4k2 = swap_w ? p.w2k2 : p.w4k2;
        const float w1k4 = swap_w ? p.w3k4 : p.w1k4;
        const float w2k4 = swap_w ? p.w4k4 : p.w2k4;
        const float w3k4 = swap_w ? p.w1k4 : p.w3k4;
        const float w4k4 = swap_w ? p.w2k4 : p.w4k4;

        const int jk2 = t_ik2;
        const int jk2p = std::min(jk2 + 1, nkq);
        const int ja2 = fortran::mod((t_ia2 - 1) + naq, naq) + 1;
        const int ja2p = fortran::mod(t_ia2 + naq, naq) + 1;
        const float qn2 =
            ((((w1k2 * nspec(jk2, ja2)) + (w2k2 * nspec(jk2p, ja2))) + (w3k2 * nspec(jk2, ja2p))) +
             (w4k2 * nspec(jk2p, ja2p))) *
            p.t2;

        const int jk4 = t_ik4;
        const int jk4p = std::min(jk4 + 1, nkq);
        const int ja4 = fortran::mod((t_ia4 - 1) + naq, naq) + 1;
        const int ja4p = fortran::mod(t_ia4 + naq, naq) + 1;
        const float qn4 =
            ((((w1k4 * nspec(jk4, ja4)) + (w2k4 * nspec(jk4p, ja4))) + (w3k4 * nspec(jk4, ja4p))) +
             (w4k4 * nspec(jk4p, ja4p))) *
            p.t4;

        const float nprod = (qn13p * (qn4 - qn2)) + ((qn2 * qn4) * qn13d);
        const float rterm = zz_lambda * p.zz;
        t13 = t13 + (rterm * nprod);
    }
    return t13;
}

void xnl_point(model::Modules& m, fortran::Io& io, const model::XnlView& v, const float* aswan_,
               const float* sigma_, const float* dir_, int ndir, int nsig, int ngrid,
               const float* depth_, int iqtype, float* snl_, const int* kcgrd_, int icmax,
               int& ierror) {
    xnl_point_body(m, io, v, aswan_, sigma_, dir_, ndir, nsig, ngrid, depth_, iqtype, snl_, kcgrd_,
                   icmax, ierror);
}

#ifdef BARRACUDA_DEVICE_FAST
// Device shortcut: SWINTFXNL as the point routine on the tables the CUDA
// backend gives the sweep, in the normal image only. Out of line, so that the
// sweep's kernel keeps its registers for the rest of the sweep.
__device__ __noinline__ int detail::swintfxnl_on_device(model::Sweep& m, fortran::Io& io,
                                                        const float* aswan_, const float* sigma_,
                                                        const float* dir_, int ndir, int nsig,
                                                        int ngrid, const float* depth_, int iqtype,
                                                        float* snl_, const int* kcgrd_, int icmax) {
    int ierror = 0;
    xnl_point_body(m, io, model::xnl(m), aswan_, sigma_, dir_, ndir, nsig, ngrid, depth_, iqtype,
                   snl_, kcgrd_, icmax, ierror);
    return ierror;
}
#endif

}  // namespace barracuda::swan
