// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBraggScat.f90.

#include "physics/swbragg2.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWBRAGG2 for the module type M: model::Sweep in the sweep on both backends,
// and model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swbragg2_body(M& m, fortran::Io& io, float* imatra_, const float* ac2_,
                                const float* dep2_, const float* kwave_, const float* cgo_,
                                const float* fbd_, const float* spcsig_, const int* idcmin_,
                                const int* idcmax_, int isstop, const float* ecos_,
                                const float* esin_, float* plbrag_, float* redc0_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 3> fbd(fbd_, {mdc, mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<float, 3> plbrag(plbrag_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, model::Swcomm3::mreds});
    const int kcgrd1 = c3.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBRAGG2");
    }

    const float d = dep2(kcgrd1);

    // The frequencies at once, each with its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        const float k = kwave(is, 1);
        const float cg = cgo(is, 1);
        const float kd = k * d;

        if (kd < 5.F) {
            const float fac = spcsig(is) / math::sinh(2.F * kd);

            const float cf = ((c3.pi2 * (fac * fac)) * fortran::powi<3>(k)) / cg;

            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                float sbragg = 0.F;

                for (int ida = 1; ida <= mdc; ++ida) {
                    const float cosdif = (ecos(id) * ecos(ida)) + (esin(id) * esin(ida));

                    const float edif = ac2(ida, is, kcgrd1) - ac2(id, is, kcgrd1);

                    const float fbdif = fbd(ida, id, is);

                    sbragg = sbragg + (((cosdif * cosdif) * fbdif) * edif);
                }

                sbragg = (cf * c3.ddir) * sbragg;

                imatra(id, is) = imatra(id, is) + sbragg;
                if (c4.testfl) {
                    plbrag(id, is, c4.iptst) = sbragg;
                }
                if constexpr (model::kRecordAdddis) {
                    redc0(id, is, 3) = redc0(id, is, 3) + sbragg;
                }

                if (m.ocpcomm4.itest > 120 && c4.testfl) {
                    io.write(m.ocpcomm4.prtest,
                             "(' BRAGG: INDX ID IS DEP CHI BRAGG:', 3i6, 3(1x,e12.4))")
                        << kcgrd1 << id << is << d << cf << sbragg;
                }
            }
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swbragg2(model::Sweep& m, fortran::Io& io, float* imatra_, const float* ac2_,
                           const float* dep2_, const float* kwave_, const float* cgo_,
                           const float* fbd_, const float* spcsig_, const int* idcmin_,
                           const int* idcmax_, int isstop, const float* ecos_, const float* esin_,
                           float* plbrag_, float* redc0_) {
    swbragg2_body(m, io, imatra_, ac2_, dep2_, kwave_, cgo_, fbd_, spcsig_, idcmin_, idcmax_,
                  isstop, ecos_, esin_, plbrag_, redc0_);
}
#endif

void swbragg2(model::Modules& m, fortran::Io& io, float* imatra_, const float* ac2_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* fbd_,
              const float* spcsig_, const int* idcmin_, const int* idcmax_, int isstop,
              const float* ecos_, const float* esin_, float* plbrag_, float* redc0_) {
    swbragg2_body(m, io, imatra_, ac2_, dep2_, kwave_, cgo_, fbd_, spcsig_, idcmin_, idcmax_,
                  isstop, ecos_, esin_, plbrag_, redc0_);
}

}  // namespace barracuda::swan
