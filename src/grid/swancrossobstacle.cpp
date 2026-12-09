// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanCrossObstacle.ftn90.

#include "grid/swancrossobstacle.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {

#ifndef __CUDA_ARCH__
int& detail::swancrossobstacle_entries() {
    static int ient = 0;
    return ient;
}
#endif

namespace {

// SwanCrossObstacle for the module type M: model::Modules for host code,
// which then copies no Sweep, and model::Sweep in SWTRCF on a device. nvcc
// makes no device code of the host's instance, whose calls of host code it
// needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD bool swancrossobstacle_body(M& m, fortran::Io& io, const float* xv_, const float* yv_,
                                         const float* xobs_, const float* yobs_) {
#ifdef __CUDA_ARCH__
    static int ient = 0;
#else
    int& ient = detail::swancrossobstacle_entries();
#endif
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanCrossObstacle");
    }
    const fortran::ArrayView<const float, 1> xv(xv_, {2});
    const fortran::ArrayView<const float, 1> yv(yv_, {2});
    const fortran::ArrayView<const float, 1> xobs(xobs_, {2});
    const fortran::ArrayView<const float, 1> yobs(yobs_, {2});

    bool crosses = true;
    const float a = xv(1) - xobs(1);
    const float b = yv(1) - yobs(1);
    const float c = xv(2) - xv(1);
    const float d = yv(2) - yv(1);
    const float e = xobs(2) - xobs(1);
    const float f = yobs(2) - yobs(1);

    // the determinant of the two segments' directions
    const float det = (e * d) - (f * c);
    if (!eqreal(m, io, det, 0.F)) {
        const float p = ((a * d) - (b * c)) / det;
        const float q = ((a * f) - (b * e)) / det;
        if (p < 0.F || p > 1.F || q < 0.F || q > 1.F) {
            crosses = false;
        }
    } else {
        crosses = false;
    }
    return crosses;
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD bool swancrossobstacle(model::Sweep& m, fortran::Io& io, const float* xv_,
                                    const float* yv_, const float* xobs_, const float* yobs_) {
    return swancrossobstacle_body(m, io, xv_, yv_, xobs_, yobs_);
}
#endif

bool swancrossobstacle(model::Modules& m, fortran::Io& io, const float* xv_, const float* yv_,
                       const float* xobs_, const float* yobs_) {
    return swancrossobstacle_body(m, io, xv_, yv_, xobs_, yobs_);
}

}  // namespace barracuda::swan
