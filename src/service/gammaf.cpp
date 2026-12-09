// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/gammaf.hpp"

#include "command/ocpmix.hpp"
#include "mathlib/math.hpp"
#include "service/gammln.hpp"

namespace barracuda::swan {

#ifndef __CUDA_ARCH__
int& detail::gammaf_entries() {
    static int ient = 0;
    return ient;
}
#endif

namespace {

// GAMMAF for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in SWTRCF on a device. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD float gammaf_body(M& m, fortran::Io& io, float xx) {
#ifdef __CUDA_ARCH__
    static int ient = 0;
#else
    int& ient = detail::gammaf_entries();
#endif
    constexpr float abig = 30.F;
    strace(m, io, ient, "GAMMAF");
    float yy = gammln(xx);
    if (yy > abig) {
        yy = abig;
    }
    if (yy < -abig) {
        yy = -abig;
    }
    return math::exp(yy);
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD float gammaf(model::Sweep& m, fortran::Io& io, float xx) {
    return gammaf_body(m, io, xx);
}
#endif

float gammaf(model::Modules& m, fortran::Io& io, float xx) {
    return gammaf_body(m, io, xx);
}

}  // namespace barracuda::swan
