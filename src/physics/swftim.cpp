// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swftim.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWFTIM for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swftim_body(M& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
                              float* imatra_, float* imatda_, float* redc0_, float* redc1_,
                              int iddlow, int iddtop, int isstop, const int* idcmin_,
                              const int* idcmax_, float* pltri_, const float* ursell_,
                              const float* biphas_, const float* qtl1_, const float* qtl2_) {
    const auto& c3 = m.swcomm3;
    constexpr int mreds = model::Swcomm3::mreds;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int msc4d = m.m_snl3.msc4d;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> biphas(biphas_, {mcgrd});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> pltri(pltri_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 2> qtl1(qtl1_, {msc4d, 2});
    const fortran::ArrayView<const float, 2> qtl2(qtl2_, {msc4d, 4});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> ursell(ursell_, {mcgrd});
    const int kcgrd1 = c3.kcgrd(1);
    const float pi = c3.pi;
    const float ddir = c3.ddir;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWFTIM");
    }

    const float biph = biphas(kcgrd1);

    // E and ED serve each direction in turn, so the directions stay in
    // SWAN's order and each loop over the frequencies is a DO CONCURRENT.
    fortran::Automatic<float, 1> e({msc});
    fortran::Automatic<float, 1> ed({msc});
    fortran::Automatic<float, 2> cdif({mdc, msc});
    fortran::Automatic<float, 2> csum({mdc, msc});

    if (!(ursell(kcgrd1) < c3.ptriad(5))) {
        // SWAN leaves SINBPH unset for any other ITRIAD; SOURCE calls SWFTIM
        // only for 2 and 3.
        float sinbph = 0.F;
        if (c3.itriad == 2) {
            sinbph = 1.F;
        } else if (c3.itriad == 3) {
            sinbph = math::sin(-biph);
        }

        int idw = 0;
        if (c3.ptriad(8) != -1.F) {
            const float pwdth = (c3.ptriad(8) * pi) / 180.F;
            idw = fortran::nint(pwdth / (2.F * ddir));
        } else {
            idw = -1;
        }

        if (idw == -1) {
            // SUM(AC2(:,:,KCGRD(1)),DIM=1) adds from zero in index order.
            fortran::do_concurrent(1, msc, [&](int is) {
                float sum = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    sum = sum + ac2(id, is, kcgrd1);
                }
                ed(is) = (((sum * 2.F) * pi) * spcsig(is)) * ddir;
            });
        }

        for (int ii = iddlow; ii <= iddtop; ++ii) {
            const int id = fortran::mod(ii - 1 + mdc, mdc) + 1;
            fortran::do_concurrent(
                1, msc, [&](int is) { e(is) = ((ac2(id, is, kcgrd1) * 2.F) * pi) * spcsig(is); });
            if (idw != -1) {
                int id1 = ii - idw;
                int id2 = ii + idw;
                if (!c3.fulcir) {
                    id1 = std::max(id1, 1);
                    id2 = std::min(id2, mdc);
                }
                ed.fill(0.F);
                for (int iddum = id1; iddum <= id2; ++iddum) {
                    const int idd = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    fortran::do_concurrent(1, msc,
                                           [&](int is) { ed(is) = ed(is) + ac2(idd, is, kcgrd1); });
                }
                fortran::do_concurrent(
                    1, msc, [&](int is) { ed(is) = ((ed(is) * 2.F) * pi) * spcsig(is); });
                if (idw != 0) {
                    fortran::do_concurrent(1, msc, [&](int is) { ed(is) = ed(is) * ddir; });
                }
            }

            // Each frequency IP adds to CSUM(ID,IP) and CDIF(ID,IP) alone. SWAN's
            // J counts P-1 sum and MSC difference interactions for each
            // frequency P below IP.
            fortran::do_concurrent(1, msc, [&](int ip) {
                int j = (((ip - 1) * (ip - 2)) / 2) + ((ip - 1) * msc);
                const float e0 = e(ip);
                const float ed0 = ed(ip);
                const float w0 = spcsig(ip);

                // Sum interactions: p - m and m give p.
                for (int im = 1; im <= ip - 1; ++im) {
                    const float em = e(im);
                    const float edm = ed(im);
                    const float wm = spcsig(im);
                    const float wpm = w0 - wm;
                    j = j + 1;
                    float epm = 0.F;
                    float edpm = 0.F;
                    if (wpm > spcsig(1)) {
                        const float wis = qtl1(j, 1);
                        const int ipm = static_cast<int>(qtl1(j, 2));
                        epm = ((1.F - wis) * e(ipm)) + (wis * e(ipm + 1));
                        edpm = ((1.F - wis) * ed(ipm)) + (wis * ed(ipm + 1));
                    } else {
                        epm = 0.F;
                        edpm = 0.F;
                    }
                    const float ee1 = 0.5F * ((em * edpm) + (edm * epm));
                    const float ee2 = 0.5F * ((e0 * edpm) + (ed0 * epm));
                    const float ee3 = 0.5F * ((em * ed0) + (edm * e0));
                    const float ft = qtl2(j, 1) * sinbph;
                    const float cc1 = qtl2(j, 2);
                    const float cc2 = qtl2(j, 3);
                    const float cc3 = qtl2(j, 4);
                    const float stri = ((cc1 * ee1) - (cc2 * ee2)) - (cc3 * ee3);
                    csum(id, ip) = csum(id, ip) + (ft * stri);
                }

                // Difference interactions: p + m and m give p.
                for (int im = 1; im <= msc; ++im) {
                    const float em = e(im);
                    const float edm = ed(im);
                    const float wm = spcsig(im);
                    const float wpm = w0 + wm;
                    j = j + 1;
                    float epm = 0.F;
                    float edpm = 0.F;
                    if (wpm < spcsig(msc)) {
                        const float wis = qtl1(j, 1);
                        const int ipm = static_cast<int>(qtl1(j, 2));
                        epm = ((1.F - wis) * e(ipm)) + (wis * e(ipm + 1));
                        edpm = ((1.F - wis) * ed(ipm)) + (wis * ed(ipm + 1));
                    } else {
                        epm = 0.F;
                        edpm = 0.F;
                    }
                    const float ee1 = 0.5F * ((em * ed0) + (edm * e0));
                    const float ee2 = 0.5F * ((e0 * edpm) + (ed0 * epm));
                    const float ee3 = 0.5F * ((em * edpm) + (edm * epm));
                    const float ft = qtl2(j, 1) * sinbph;
                    const float cc1 = qtl2(j, 2);
                    const float cc2 = qtl2(j, 3);
                    const float cc3 = qtl2(j, 4);
                    const float stri = ((cc1 * ee1) - (cc2 * ee2)) - (cc3 * ee3);
                    cdif(id, ip) = cdif(id, ip) + (ft * stri);
                }
            });
        }

        fortran::do_concurrent(1, isstop, [&](int is) {
            const float sigpi = (spcsig(is) * 2.F) * pi;
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                const float stri = (2.F * csum(id, is)) - (4.F * cdif(id, is));
                if (m.swcomm4.testfl) {
                    pltri(id, is, m.swcomm4.iptst) = stri / sigpi;
                }
                if (stri > 0.F) {
                    imatra(id, is) = imatra(id, is) + (stri / sigpi);
                    if constexpr (model::kRecordAdddis) {
                        redc0(id, is, 2) = redc0(id, is, 2) + (stri / sigpi);
                    }
                } else {
                    // swancom4.f:5299, and 5301 with the same result: maxss, 1.E-18 the
                    // source.
                    imatda(id, is) = imatda(id, is) -
                                     (stri / fortran::maxss(ac2(id, is, kcgrd1) * sigpi, 1.E-18F));
                    if constexpr (model::kRecordAdddis) {
                        redc1(id, is, 2) =
                            redc1(id, is, 2) +
                            (stri / fortran::maxss(ac2(id, is, kcgrd1) * sigpi, 1.E-18F));
                    }
                }
            }
        });
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swftim(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
                         float* imatra_, float* imatda_, float* redc0_, float* redc1_, int iddlow,
                         int iddtop, int isstop, const int* idcmin_, const int* idcmax_,
                         float* pltri_, const float* ursell_, const float* biphas_,
                         const float* qtl1_, const float* qtl2_) {
    swftim_body(m, io, ac2_, spcsig_, imatra_, imatda_, redc0_, redc1_, iddlow, iddtop, isstop,
                idcmin_, idcmax_, pltri_, ursell_, biphas_, qtl1_, qtl2_);
}
#endif

void swftim(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            float* imatra_, float* imatda_, float* redc0_, float* redc1_, int iddlow, int iddtop,
            int isstop, const int* idcmin_, const int* idcmax_, float* pltri_, const float* ursell_,
            const float* biphas_, const float* qtl1_, const float* qtl2_) {
    swftim_body(m, io, ac2_, spcsig_, imatra_, imatda_, redc0_, redc1_, iddlow, iddtop, isstop,
                idcmin_, idcmax_, pltri_, ursell_, biphas_, qtl1_, qtl2_);
}

}  // namespace barracuda::swan
