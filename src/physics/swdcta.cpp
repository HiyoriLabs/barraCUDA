// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/swdcta.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swdcta(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                         const float* cgo_, const float* spcsig_, float* imatra_, float* imatda_,
                         float* redc0_, float* redc1_, int iddlow, int iddtop, int isstop,
                         const int* idcmin_, const int* idcmax_, float sigm, float* pltri_,
                         const float* ursell_, const float* biphas_, const float* qtl1_,
                         const float* qtl2_) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int msc4d = m.m_snl3.msc4d;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mreds = model::Swcomm3::mreds;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c.mcgrd});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<float, 3> pltri(pltri_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 1> ursell(ursell_, {c.mcgrd});
    const fortran::ArrayView<const float, 1> biphas(biphas_, {c.mcgrd});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 2> qtl1(qtl1_, {msc4d, 2});
    const fortran::ArrayView<const float, 2> qtl2(qtl2_, {msc4d, 2});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const int k1 = c.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWDCTA");
    }

    const float dep = dep2(k1);
    const float biph = biphas(k1);
    const float p = c.ptriad(2);

    // SWAN's E(MSC), one for each direction, so that the directions can be
    // computed at once.
    fortran::Automatic<float, 2> e({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> san({mdc, msc}, 0.F);
    fortran::Automatic<float, 2> sap({mdc, msc}, 0.F);

    if (!(ursell(k1) < c.ptriad(5))) {
        const float sinbph = math::sin(-biph);
        const float km = sigm / math::sqrt(c.grav * dep);
        const float ft = dep * sigm;
        const float ft2 = ft * ft;
        const float beta = ((c.ptriad(1) / ft2) * sinbph) * math::pow(km, 2.F - p);

        // IDDLOW to IDDTOP span at most MDC directions, so each iteration
        // has its own ID.
        fortran::do_concurrent(iddlow, iddtop, [&](int iddum) {
            const int id = (iddum - 1 + mdc) % mdc + 1;
            for (int is = 1; is <= msc; ++is) {
                e(id, is) = ac2(id, is, k1) * spcsig(is);
            }
            int j = 0;
            for (int is1 = 1; is1 <= msc; ++is1) {
                const float sig1 = spcsig(is1);
                const float e1 = e(id, is1);
                for (int is2 = is1 + 1; is2 <= msc; ++is2) {
                    const float sig2 = spcsig(is2);
                    const float e2 = e(id, is2);
                    const float sig3 = sig2 - sig1;
                    ++j;
                    if (sig3 > spcsig(1)) {
                        const float wis = qtl1(j, 1);
                        const int is3 = static_cast<int>(qtl1(j, 2));
                        const float e3 = (1.F - wis) * e(id, is3) + wis * e(id, is3 + 1);
                        const float stri1 = (qtl2(j, 1) * e3) * e1;
                        const float stri2 = (qtl2(j, 2) * e3) * e2;
                        san(id, is1) = san(id, is1) + (stri1 * c.frintf) * sig2;
                        sap(id, is1) = sap(id, is1) + (stri2 * c.frintf) * sig2;
                        san(id, is2) = san(id, is2) + (stri2 * c.frintf) * sig1;
                        sap(id, is2) = sap(id, is2) + (stri1 * c.frintf) * sig1;
                    }
                }
            }
        });

        fortran::do_concurrent(1, isstop, [&](int is) {
            const float cg = cgo(is, 1);
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = (iddum - 1 + mdc) % mdc + 1;
                float stri = (beta * cg) * (sap(id, is) - san(id, is));
                if (m.swcomm4.testfl) {
                    pltri(id, is, m.swcomm4.iptst) = stri;
                }
                stri = (beta * cg) * sap(id, is);
                imatra(id, is) = imatra(id, is) + stri;
                if constexpr (model::kRecordAdddis) {
                    redc0(id, is, 2) = redc0(id, is, 2) + stri;
                }
                // swancom4.f:4394: maxss, 1.E-18 the source.
                stri = ((beta * cg) * san(id, is)) / fortran::maxss(ac2(id, is, k1), 1.E-18F);
                imatda(id, is) = imatda(id, is) + stri;
                if constexpr (model::kRecordAdddis) {
                    redc1(id, is, 2) = redc1(id, is, 2) - stri;
                }
            }
        });
    }
}

}  // namespace barracuda::swan
