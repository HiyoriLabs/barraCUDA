#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWTRCF (swanser.ftn): for both links from grid point 1, sets OBREDF to
// the transmission coefficients of the obstacle LINK names, one where the
// link crosses none. The coefficient is constant, after Goda and Seelig,
// after d'Angremond and Van der Meer, or given per frequency, or per
// frequency and direction, and may depend on the freeboard. Where an
// obstacle side crosses the link, REFLECT adds the reflected action to
// REFLSO, and so does the infragravity energy that the obstacle radiates
// seaward.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swtrcf(model::Modules& m, fortran::Io& io, const float* dep2_, const float* wlev2_,
            const float* chs_, const int* link_, float* obredf_, const float* ac2_, float* reflso_,
            const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_, const float* cax_,
            const float* cay_, const float* rdx_, const float* rdy_, const bool* anybin_,
            const float* spcsig_, const float* spcdir_, const float* cgo_, const float* kwave_,
            const float* hss2_, const float* tss2_, const float* dss2_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with the obstacles that the
// CUDA backend gives the sweep (model/sweep_arrays.hpp).
__device__ void swtrcf(model::Sweep& m, fortran::Io& io, const float* dep2_, const float* wlev2_,
                       const float* chs_, const int* link_, float* obredf_, const float* ac2_,
                       float* reflso_, const int* kgrpnt_, const float* xcgrid_,
                       const float* ycgrid_, const float* cax_, const float* cay_,
                       const float* rdx_, const float* rdy_, const bool* anybin_,
                       const float* spcsig_, const float* spcdir_, const float* cgo_,
                       const float* kwave_, const float* hss2_, const float* tss2_,
                       const float* dss2_);
#endif

}  // namespace barracuda::swan
