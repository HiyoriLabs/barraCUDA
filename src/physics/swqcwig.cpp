// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swqcwig.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/qc_wigner.hpp"

namespace barracuda::swan {

namespace {

// SWQCWIG for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep on a device. nvcc makes no device code of
// the host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swqcwig_body(M& m, fortran::Io& io, float* w_, float* dwdx_, float* dwdy_,
                               const float* ac2_, const float* dep2_, const float* rdx_,
                               const float* rdy_, const float* spcdir_, const float* spcsig_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& q = model::qcm(m);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int mkxc = q.mkxc;
    const int mkyc = q.mkyc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<float, 2> dwdx(dwdx_, {mkyc, mkxc});
    const fortran::ArrayView<float, 2> dwdy(dwdy_, {mkyc, mkxc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {2});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {2});
    const fortran::ArrayView<float, 3> w(w_, {mkyc, mkxc, 5});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWQCWIG");
    }

    // first, transform action density to Wigner distribution in wave number
    // space ...
    for (int ic = 1; ic <= 5; ++ic) {  // central differences with 5-point stencil
        const int indx = c3.kcgrd(ic);

        const float dp = dep2(indx);

        // The grid's points at once: on the host IKX outer and IKY inner, as
        // in SWAN.
        if (dp > c3.depmin && indx > 1) {
            fortran::do_concurrent(1, mkyc, 1, mkxc, [&](int iky, int ikx) {
                w(iky, ikx, ic) =
                    qc_wigner(m, q.kx(ikx), q.ky(iky), dp, &ac2(1, 1, indx), spcdir_, spcsig_);
            });
        } else {
            fortran::do_concurrent(1, mkyc, 1, mkxc,
                                   [&](int iky, int ikx) { w(iky, ikx, ic) = 0.F; });
        }
    }

    // ... then compute the derivatives
    if (c4.propsl == 2) {
        fortran::do_concurrent(1, mkyc, 1, mkxc, [&](int iky, int ikx) {
            if (w(iky, ikx, 1) != 0.F) {
                dwdx(iky, ikx) = 0.5F * rdx(1) * (w(iky, ikx, 5) - w(iky, ikx, 2)) +
                                 0.5F * rdx(2) * (w(iky, ikx, 4) - w(iky, ikx, 3));

                dwdy(iky, ikx) = 0.5F * rdy(1) * (w(iky, ikx, 5) - w(iky, ikx, 2)) +
                                 0.5F * rdy(2) * (w(iky, ikx, 4) - w(iky, ikx, 3));
            } else {
                dwdx(iky, ikx) = 0.F;

                dwdy(iky, ikx) = 0.F;
            }
        });
    } else if (c4.propsl == 1) {
        fortran::do_concurrent(1, mkyc, 1, mkxc, [&](int iky, int ikx) {
            if (w(iky, ikx, 1) != 0.F) {
                dwdx(iky, ikx) = (rdx(1) + rdx(2)) * w(iky, ikx, 1) - rdx(1) * w(iky, ikx, 2) -
                                 rdx(2) * w(iky, ikx, 3);

                dwdy(iky, ikx) = (rdy(1) + rdy(2)) * w(iky, ikx, 1) - rdy(1) * w(iky, ikx, 2) -
                                 rdy(2) * w(iky, ikx, 3);
            } else {
                dwdx(iky, ikx) = 0.F;

                dwdy(iky, ikx) = 0.F;
            }
        });
    }
}

}  // namespace

void swqcwig(model::Modules& m, fortran::Io& io, float* w_, float* dwdx_, float* dwdy_,
             const float* ac2_, const float* dep2_, const float* rdx_, const float* rdy_,
             const float* spcdir_, const float* spcsig_) {
    swqcwig_body(m, io, w_, dwdx_, dwdy_, ac2_, dep2_, rdx_, rdy_, spcdir_, spcsig_);
}

#if defined(__CUDACC__)
// Out of line: see qcsource_on_device (qcsource.cpp).
__attribute__((noinline)) __device__ void swqcwig(model::Sweep& m, fortran::Io& io, float* w_,
                                                  float* dwdx_, float* dwdy_, const float* ac2_,
                                                  const float* dep2_, const float* rdx_,
                                                  const float* rdy_, const float* spcdir_,
                                                  const float* spcsig_) {
    swqcwig_body(m, io, w_, dwdx_, dwdy_, ac2_, dep2_, rdx_, rdy_, spcdir_, spcsig_);
}
#endif

}  // namespace barracuda::swan
