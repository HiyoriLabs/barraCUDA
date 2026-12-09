// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swlta.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWLTA for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swlta_body(M& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                             const float* cgo_, const float* spcsig_, float* imatra_,
                             float* imatda_, float* redc0_, float* redc1_, int iddlow, int iddtop,
                             int isstop, const int* idcmin_, const int* idcmax_, float smebrk,
                             float* pltri_, const float* ursell_, const float* biphas_,
                             const float* qtl2_) {
    const auto& c3 = m.swcomm3;
    const auto& s3 = m.m_snl3;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mreds = model::Swcomm3::mreds;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> biphas(biphas_, {mcgrd});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> pltri(pltri_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 2> qtl2(qtl2_, {msc, 2});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> ursell(ursell_, {mcgrd});
    const int kcgrd1 = c3.kcgrd(1);
    const float pi = c3.pi;
    const float ddir = c3.ddir;
    const bool testfl = m.swcomm4.testfl;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWLTA");
    }

    const float dep = dep2(kcgrd1);
    const float biph = biphas(kcgrd1);

    // E and ED serve each direction in turn, so the directions stay in
    // SWAN's order and each loop over the frequencies is a DO CONCURRENT.
    fortran::Automatic<float, 1> e({msc});
    fortran::Automatic<float, 1> ed({msc});
    fortran::Automatic<float, 2> sa({mdc, msc + s3.isp1(2)});
    fortran::Automatic<float, 2> sa3({mdc, msc + s3.isp1(3)});

    int ismax = 1;
    for (int is = 1; is <= msc; ++is) {
        if (spcsig(is) < c3.ptriad(2) * smebrk) {
            ismax = is;
        }
    }
    ismax = std::min(ismax, std::min(msc + s3.isp1(2), msc + s3.isp1(3)));
    if (c3.itriad == 1 && !(c3.ptriad(2) != -1.F)) {
        ismax = msc;
    }

    if (!(ursell(kcgrd1) < c3.ptriad(5))) {
        const float sinbph = math::sin(-biph);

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

            fortran::do_concurrent(1, ismax, [&](int is) {
                const float e0 = e(is);
                const float ed0 = ed(is);

                float em = 0.F;
                float edm = 0.F;
                if (is > -s3.ism1(2, 1)) {
                    em = (s3.wism(2, 1) * e(is + s3.ism1(2, 1))) +
                         (s3.wism1(2, 1) * e(is + s3.ism(2, 1)));
                    edm = (s3.wism(2, 1) * ed(is + s3.ism1(2, 1))) +
                          (s3.wism1(2, 1) * ed(is + s3.ism(2, 1)));
                } else {
                    em = 0.F;
                    edm = 0.F;
                }

                float ft = qtl2(is, 1) * sinbph;

                // swancom4.f:4030: maxss, 0. the source.
                sa(id, is) = fortran::maxss(ft * ((edm * (em - e0)) - (ed0 * em)), 0.F);

                float epm = 0.F;
                float edpm = 0.F;
                if (is > -s3.ism1(3, 1)) {
                    epm = (s3.wism(3, 1) * e(is + s3.ism1(3, 1))) +
                          (s3.wism1(3, 1) * e(is + s3.ism(3, 1)));
                    edpm = (s3.wism(3, 1) * ed(is + s3.ism1(3, 1))) +
                           (s3.wism1(3, 1) * ed(is + s3.ism(3, 1)));
                } else {
                    epm = 0.F;
                    edpm = 0.F;
                }

                if (is > -s3.ism1(3, 2)) {
                    em = (s3.wism(3, 2) * e(is + s3.ism1(3, 2))) +
                         (s3.wism1(3, 2) * e(is + s3.ism(3, 2)));
                    edm = (s3.wism(3, 2) * ed(is + s3.ism1(3, 2))) +
                          (s3.wism1(3, 2) * ed(is + s3.ism(3, 2)));
                } else {
                    em = 0.F;
                    edm = 0.F;
                }

                const float ee1 = 0.5F * ((em * edpm) + (edm * epm));
                const float ee2 = 0.5F * ((e0 * edpm) + (ed0 * epm));
                const float ee3 = 0.5F * ((em * ed0) + (edm * e0));

                ft = qtl2(is, 2) * sinbph;
                if (c3.itriad == 11) {
                    ft = 0.F;
                }

                // swancom4.f:4066: maxss, 0. the source.
                sa3(id, is) = fortran::maxss(ft * ((ee1 - ee2) - ee3), 0.F);
            });
        }

        fortran::do_concurrent(1, isstop, [&](int is) {
            const float sigpi = (spcsig(is) * 2.F) * pi;
            // SWAN's CG starts at 1 and is CGO(IS,1) at each frequency but
            // with ITRIAD 11, so each frequency takes its own.
            float cg = 1.F;
            if (c3.itriad != 11) {
                cg = cgo(is, 1);
            }
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                float stri = sa(id, is) - (2.F * ((s3.wisp(2) * sa(id, is + s3.isp1(2))) +
                                                  (s3.wisp1(2) * sa(id, is + s3.isp(2)))));
                stri = (stri + sa3(id, is)) - (2.F * ((s3.wisp(3) * sa3(id, is + s3.isp1(3))) +
                                                      (s3.wisp1(3) * sa3(id, is + s3.isp(3)))));
                stri = cg * stri;
                if (testfl) {
                    pltri(id, is, m.swcomm4.iptst) = stri / sigpi;
                }
                if (stri > 0.F) {
                    imatra(id, is) = imatra(id, is) + (stri / sigpi);
                    if constexpr (model::kRecordAdddis) {
                        redc0(id, is, 2) = redc0(id, is, 2) + (stri / sigpi);
                    }
                } else {
                    // swancom4.f:4100, and 4102 with the same result: maxss, 1.E-18 the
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

    if (m.ocpcomm4.itest >= 5 && testfl) {
        const int printf_ = m.ocpcomm4.printf;
        io.write(printf_, "(' SWLTA: KCGRD ISMAX  :',2I4)") << kcgrd1 << ismax;
        io.write(printf_, "(' SWLTA: G DEP   :',2E12.4)") << c3.grav << dep;
        io.write(printf_, "(' SWLTA: P(1) P(2) P4) URSELL  :',4E12.4)")
            << c3.ptriad(1) << c3.ptriad(2) << ursell(kcgrd1);
        io.write(printf_, "(' SWLTA: SMEBRK B SIN(-B) :',3E12.4)")
            << smebrk << biph << math::sin(-biph);
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swlta(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                        const float* cgo_, const float* spcsig_, float* imatra_, float* imatda_,
                        float* redc0_, float* redc1_, int iddlow, int iddtop, int isstop,
                        const int* idcmin_, const int* idcmax_, float smebrk, float* pltri_,
                        const float* ursell_, const float* biphas_, const float* qtl2_) {
    swlta_body(m, io, ac2_, dep2_, cgo_, spcsig_, imatra_, imatda_, redc0_, redc1_, iddlow, iddtop,
               isstop, idcmin_, idcmax_, smebrk, pltri_, ursell_, biphas_, qtl2_);
}
#endif

void swlta(model::Modules& m, fortran::Io& io, const float* ac2_, const float* dep2_,
           const float* cgo_, const float* spcsig_, float* imatra_, float* imatda_, float* redc0_,
           float* redc1_, int iddlow, int iddtop, int isstop, const int* idcmin_,
           const int* idcmax_, float smebrk, float* pltri_, const float* ursell_,
           const float* biphas_, const float* qtl2_) {
    swlta_body(m, io, ac2_, dep2_, cgo_, spcsig_, imatra_, imatda_, redc0_, redc1_, iddlow, iddtop,
               isstop, idcmin_, idcmax_, smebrk, pltri_, ursell_, biphas_, qtl2_);
}

}  // namespace barracuda::swan
