// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/degcnv.hpp"

#include "command/ocpmix.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

#ifndef __CUDA_ARCH__
int& detail::degcnv_entries() {
    static int ient = 0;
    return ient;
}
#endif

namespace {

// DEGCNV for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in SWTRCF on a device. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD float degcnv_body(M& m, fortran::Io& io, float degree) {
#ifdef __CUDA_ARCH__
    static int ient = 0;
#else
    int& ient = detail::degcnv_entries();
#endif
    strace(m, io, ient, "DEGCNV");

    float degcnv = 0.F;
    if (m.swcomm3.bnaut) {
        degcnv = (180.F + m.swcomm3.dnorth) - degree;
    } else {
        degcnv = degree;
    }

    if (degcnv >= 360.F) {
        degcnv = fortran::mod(degcnv, 360.F);
    } else if (degcnv < 0.F) {
        degcnv = fortran::mod(degcnv, 360.F) + 360.F;
    }
    return degcnv;
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD float degcnv(model::Sweep& m, fortran::Io& io, float degree) {
    return degcnv_body(m, io, degree);
}
#endif

float degcnv(model::Modules& m, fortran::Io& io, float degree) {
    return degcnv_body(m, io, degree);
}

}  // namespace barracuda::swan
