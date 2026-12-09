// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBraggScat.f90.

#include "physics/swbragg3.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWBRAGG3 for the module type M: model::Sweep in the sweep on both backends,
// and model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swbragg3_body(M& m, fortran::Io& io, float* membrg_, const float* ac2_,
                                const float* dep2_, const float* kwave_, const float* cgo_,
                                const float* fbd_, const float* spcsig_, const float* ecos_,
                                const float* esin_) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> membrg(membrg_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 3> fbd(fbd_, {mdc, mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const int kcgrd1 = c3.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBRAGG3");
    }

    const float d = dep2(kcgrd1);

    // The frequencies at once, each with its own bins.
    fortran::do_concurrent(1, msc, [&](int is) {
        const float k = kwave(is, 1);
        const float cg = cgo(is, 1);
        const float kd = k * d;

        if (kd < 5.F) {
            const float fac = spcsig(is) / math::sinh(2.F * kd);

            const float cf = ((c3.pi2 * (fac * fac)) * fortran::powi<3>(k)) / cg;

            for (int id = 1; id <= mdc; ++id) {
                float sbragg = 0.F;

                for (int ida = 1; ida <= mdc; ++ida) {
                    const float cosdif = (ecos(id) * ecos(ida)) + (esin(id) * esin(ida));

                    const float edif = ac2(ida, is, kcgrd1) - ac2(id, is, kcgrd1);

                    const float fbdif = fbd(ida, id, is);

                    sbragg = sbragg + (((cosdif * cosdif) * fbdif) * edif);
                }

                membrg(id, is, kcgrd1) = (cf * c3.ddir) * sbragg;
            }
        } else {
            for (int id = 1; id <= mdc; ++id) {
                membrg(id, is, kcgrd1) = 0.F;
            }
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swbragg3(model::Sweep& m, fortran::Io& io, float* membrg_, const float* ac2_,
                           const float* dep2_, const float* kwave_, const float* cgo_,
                           const float* fbd_, const float* spcsig_, const float* ecos_,
                           const float* esin_) {
    swbragg3_body(m, io, membrg_, ac2_, dep2_, kwave_, cgo_, fbd_, spcsig_, ecos_, esin_);
}
#endif

void swbragg3(model::Modules& m, fortran::Io& io, float* membrg_, const float* ac2_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* fbd_,
              const float* spcsig_, const float* ecos_, const float* esin_) {
    swbragg3_body(m, io, membrg_, ac2_, dep2_, kwave_, cgo_, fbd_, spcsig_, ecos_, esin_);
}

}  // namespace barracuda::swan
