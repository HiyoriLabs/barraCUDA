// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBraggScat.f90.

#include "physics/swfb.hpp"

#include <cmath>
#include <limits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "model/sweep_arrays.hpp"

namespace barracuda::swan {

namespace {

// SWFB for the module type M: model::Modules for host code, and model::Sweep on
// a device, which reads SwanBraggScat through model::bragg. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swfb_body(M& m, fortran::Io& io, float* fbd_, const float* dep2_,
                            const float* kwave_, const float* ecos_, const float* esin_) {
    const auto& c3 = m.swcomm3;
    const auto& bragg = model::bragg(m);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 3> fbd(fbd_, {mdc, mdc, msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const auto& fb = bragg.fb;
    const int mkbx = bragg.mkbx;
    const int mkby = bragg.mkby;
    const float dkbx = bragg.dkbx;
    const float dkby = bragg.dkby;
    const int kcgrd1 = c3.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWFB");
    }

    // FBD = 0, element by element in memory order.
    fortran::do_concurrent(0, (mdc * mdc * msc) - 1, [&](int i) { fbd.data()[i] = 0.F; });

    // MAXVAL skips NaNs: past the first element that is not, gfortran's loop is
    // SwanBraggScat.f90:867's maxss, with the element the destination and the
    // maximum the source. When all are NaN, MAXVAL gives NaN and this loop
    // -HUGE, and both fail the test below.
    float fmax = -std::numeric_limits<float>::max();
    for (fortran::Index j = fb.lbound(1); j <= fb.ubound(1); ++j) {
        for (fortran::Index i = fb.lbound(0); i <= fb.ubound(0); ++i) {
            fmax = fortran::maxss(std::abs(fb(i, j, kcgrd1)), fmax);
        }
    }
    if (!(fmax > 1.E-6F)) {
        return;
    }

    const float d = dep2(kcgrd1);

    const float kcuti = 1.F / c3.pbrag(2);

    // The origin of the wave number space, from the Nyquist wave number.
    float kxo = -((0.5F * static_cast<float>(mkbx)) * dkbx);
    if (fortran::mod(mkbx, 2) != 0) {
        kxo = kxo + (0.5F * dkbx);
    }

    float kyo = -((0.5F * static_cast<float>(mkby)) * dkby);
    if (fortran::mod(mkby, 2) != 0) {
        kyo = kyo + (0.5F * dkby);
    }

    // The frequencies at once, each with its own elements.
    fortran::do_concurrent(1, msc, [&](int is) {
        const float k = kwave(is, 1);
        const float kd = k * d;

        if (kd < 5.F) {
            const float kcoff2 = (kcuti * k) * (kcuti * k);

            for (int id = 1; id <= mdc; ++id) {
                for (int ida = 1; ida <= mdc; ++ida) {
                    const float lx = k * (ecos(id) - ecos(ida));
                    const float ly = k * (esin(id) - esin(ida));

                    if ((lx * lx) + (ly * ly) > kcoff2) {
                        const float ikb = (lx - kxo) / dkbx;
                        const float jkb = (ly - kyo) / dkby;

                        int ik = 0;
                        float sxk2 = 0.F;
                        if (!(ikb > 0.F)) {
                            ik = 1;
                            sxk2 = 0.F;
                        } else if (!(ikb < static_cast<float>(mkbx - 1))) {
                            ik = mkbx - 1;
                            sxk2 = 1.F;
                        } else {
                            ik = static_cast<int>(ikb);
                            sxk2 = ikb - static_cast<float>(ik);
                            ik = ik + 1;
                        }

                        int jk = 0;
                        float syk2 = 0.F;
                        if (!(jkb > 0.F)) {
                            jk = 1;
                            syk2 = 0.F;
                        } else if (!(jkb < static_cast<float>(mkby - 1))) {
                            jk = mkby - 1;
                            syk2 = 1.F;
                        } else {
                            jk = static_cast<int>(jkb);
                            syk2 = jkb - static_cast<float>(jk);
                            jk = jk + 1;
                        }

                        const float sxk1 = 1.F - sxk2;
                        const float syk1 = 1.F - syk2;

                        fbd(ida, id, is) = ((((sxk1 * syk1) * fb(ik, jk, kcgrd1)) +
                                             ((sxk1 * syk2) * fb(ik, jk + 1, kcgrd1))) +
                                            ((sxk2 * syk1) * fb(ik + 1, jk, kcgrd1))) +
                                           ((sxk2 * syk2) * fb(ik + 1, jk + 1, kcgrd1));
                    }
                }
            }
        }
    });
}

}  // namespace

void swfb(model::Modules& m, fortran::Io& io, float* fbd_, const float* dep2_, const float* kwave_,
          const float* ecos_, const float* esin_) {
    swfb_body(m, io, fbd_, dep2_, kwave_, ecos_, esin_);
}

#if defined(__CUDACC__)
__device__ void swfb(model::Sweep& m, fortran::Io& io, float* fbd_, const float* dep2_,
                     const float* kwave_, const float* ecos_, const float* esin_) {
    swfb_body(m, io, fbd_, dep2_, kwave_, ecos_, esin_);
}
#endif

}  // namespace barracuda::swan
