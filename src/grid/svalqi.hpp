#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SVALQI (swanmain.ftn): the value at (xp, yp), computational grid point
// (ixc, iyc), of the quantity arrinp given on input grid igrid, interpolated
// bilinearly and skipping exception values. Outside the input grid it is 0
// unless zero is nonzero.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

float svalqi(model::Modules& m, fortran::Io& io, float xp, float yp, int igrid,
             const float* arrinp_, int zero, int ixc, int iyc);
#if defined(__CUDACC__)
// From the sweep, where the quasi-coherent model interpolates its input
// fields: the same.
BARRACUDA_HD float svalqi(model::Sweep& m, fortran::Io& io, float xp, float yp, int igrid,
                          const float* arrinp_, int zero, int ixc, int iyc);
#endif

namespace detail {
// SVALQI's count of its entries for STRACE, which both overloads share, as
// SWAN has one SVALQI.
int& svalqi_entries();
}  // namespace detail

// SVALQI for the module type M, from DO CONCURRENT's body, which is code of
// the host and the device and so can't call SVALQI's host overload itself.
// nvcc makes no device code of the host's instance, whose call it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD float svalqi_for(M& m, fortran::Io& io, float xp, float yp, int igrid,
                              const float* arrinp_, int zero, int ixc, int iyc) {
    return svalqi(m, io, xp, yp, igrid, arrinp_, zero, ixc, iyc);
}

}  // namespace barracuda::swan
