#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWINTFXNL (swancom4.f): the interface of SOURCE with the exact quadruplets
// of G. van Vledder (m_xnldata.hpp). For the grid point kcgrd(1), it gives
// XNL_MAIN the action density spectrum aswan as A(sigma, theta) and returns
// the transfer rate in snl, in SWAN's order of indices. iqtype is SWAN's
// IQUAD, 51, 52 or 53; ierror is 1 for another value, or XNL_MAIN's error.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swintfxnl(model::Modules& m, fortran::Io& io, const float* aswan_, const float* sigma_,
               const float* dir_, int ndir, int nsig, int ngrid, const float* depth_, int iqtype,
               float* snl_, const int* kcgrd_, int icmax, int& ierror);

#if defined(__CUDACC__)
namespace detail {

// The transfer rate on a device, from the point routine of xnl_device.hpp
// on the tables the CUDA backend makes after XNL_INIT (model::xnl), out of
// line; it returns ierror. Only the normal image defines it: the diagnostic
// image refuses QUAD 51 to 53.
__device__ int swintfxnl_on_device(model::Sweep& m, fortran::Io& io, const float* aswan_,
                                   const float* sigma_, const float* dir_, int ndir, int nsig,
                                   int ngrid, const float* depth_, int iqtype, float* snl_,
                                   const int* kcgrd_, int icmax);

}  // namespace detail

// SWINTFXNL on a device, which SOURCE calls through
// BARRACUDA_HOST_VIA_MODULES. Inline, so that SOURCE keeps IQERR in a
// register rather than in local memory for the routine out of line.
__device__ inline void swintfxnl(model::Sweep& m, fortran::Io& io, const float* aswan_,
                                 const float* sigma_, const float* dir_, int ndir, int nsig,
                                 int ngrid, const float* depth_, int iqtype, float* snl_,
                                 const int* kcgrd_, int icmax, int& ierror) {
#ifdef BARRACUDA_DEVICE_FAST
    ierror = detail::swintfxnl_on_device(m, io, aswan_, sigma_, dir_, ndir, nsig, ngrid, depth_,
                                         iqtype, snl_, kcgrd_, icmax);
#else
    // A stop: the diagnostic image refuses QUAD 51 to 53.
    __trap();
#endif
}
#endif

}  // namespace barracuda::swan
