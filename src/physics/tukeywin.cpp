// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/tukeywin.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// tukeywin for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in the sweep. nvcc makes no device code
// of the host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void tukeywin_body(M& m, fortran::Io& io, double* a_, int n) {
    const fortran::ArrayView<double, 2> a(a_, {n, n});
    // taper (note: must be in between 0 and 0.5)
    constexpr float w = 0.2F;
    const float pi = m.swcomm3.pi;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "tukeywin");
    }

    const float f = w * static_cast<float>(n - 1);

    for (int iy = 1; iy <= n; ++iy) {
        float yw = 0.F;
        if (static_cast<float>(iy - 1) < f) {
            yw = 1.F + math::cos(pi * (static_cast<float>(iy - 1) / f - 1.F));
        } else if (static_cast<float>(n - iy) < f) {
            yw = 1.F + math::cos(pi * (static_cast<float>(n - iy) / f - 1.F));
        } else {
            yw = 2.F;
        }

        // The row's elements at once.
        fortran::do_concurrent(1, n, [&](int ix) {
            float xw = 0.F;
            if (static_cast<float>(ix - 1) < f) {
                xw = 1.F + math::cos(pi * (static_cast<float>(ix - 1) / f - 1.F));
            } else if (static_cast<float>(n - ix) < f) {
                xw = 1.F + math::cos(pi * (static_cast<float>(n - ix) / f - 1.F));
            } else {
                xw = 2.F;
            }

            a(ix, iy) = static_cast<double>(0.25F) * a(ix, iy) * static_cast<double>(xw) *
                        static_cast<double>(yw);
        });
    }
}

}  // namespace

void tukeywin(model::Modules& m, fortran::Io& io, double* a_, int n) {
    tukeywin_body(m, io, a_, n);
}

#if defined(__CUDACC__)
BARRACUDA_HD void tukeywin(model::Sweep& m, fortran::Io& io, double* a_, int n) {
    tukeywin_body(m, io, a_, n);
}
#endif

}  // namespace barracuda::swan
