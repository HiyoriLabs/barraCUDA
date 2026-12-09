#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SVEG (swancom2.f): dissipation by vegetation. IVEG 1 is Suzuki et al.
// (2011): one factor from the mean wave number kmespc, the mean frequency
// smebrk and etot, times the sum over the vegetation layers LAYH below the
// water level of drag VEGDRL, stem diameter VEGDIL and density VEGNSL; it
// returns without effect where kmespc times the depth exceeds 10. IVEG 2 is
// Jacobsen et al. (2019): the first layer's canopy factor times, per
// frequency, Simpson's rule in 20 intervals over the canopy height of the
// orbital velocity spectrum of AC2 (M_GENARR). With VARNPL both factors scale
// with the plant density npla2. The rate goes into the diagonal imatda and,
// on the host (model::kRecordAdddis), into dissc1(:,:,5) in the directions of
// the sweep at the frequencies up to isstop, and with TESTFL its negative into
// plvegt.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void sveg(model::Modules& m, fortran::Io& io, const float* dep2_, float* imatda_, float etot,
          float smebrk, const float* kwave_, float kmespc, float* plvegt_, const int* idcmin_,
          const int* idcmax_, int isstop, float* dissc1_, const float* npla2_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with the arrays of M_GENARR
// that the CUDA backend gives the sweep (model/sweep_arrays.hpp).
__device__ void sveg(model::Sweep& m, fortran::Io& io, const float* dep2_, float* imatda_,
                     float etot, float smebrk, const float* kwave_, float kmespc, float* plvegt_,
                     const int* idcmin_, const int* idcmax_, int isstop, float* dissc1_,
                     const float* npla2_);
#endif

}  // namespace barracuda::swan
