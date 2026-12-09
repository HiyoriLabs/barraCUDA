#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCWIG (SwanQCM.ftn90): on a structured grid, the Wigner distribution
// W(MKYC,MKXC,5) at the five points KCGRD(1..5) of the stencil, which is the
// action density interpolated bilinearly to the frequency and direction of
// each point of the wave number grid KX, KY times the Jacobian cg/k, or zero
// at a dry point, a point outside the grid or outside the spectral grid; and
// its derivatives dwdx and dwdy at the point KCGRD(1), by central differences
// (PROPSL 2) or upwind (PROPSL 1) with the contravariant base vectors rdx and
// rdy, zero where W(:,:,1) is zero. Other PROPSL values leave the
// derivatives as they are.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void swqcwig(model::Modules& m, fortran::Io& io, float* w_, float* dwdx_, float* dwdy_,
             const float* ac2_, const float* dep2_, const float* rdx_, const float* rdy_,
             const float* spcdir_, const float* spcsig_);

#if defined(__CUDACC__)
// The same on a device, for the warp's Sweep, with SwanQCM's wave number grid
// that the CUDA backend gives the sweep (model/sweep_arrays.hpp). Its lanes
// share out the grid's points.
__device__ void swqcwig(model::Sweep& m, fortran::Io& io, float* w_, float* dwdx_, float* dwdy_,
                        const float* ac2_, const float* dep2_, const float* rdx_, const float* rdy_,
                        const float* spcdir_, const float* spcsig_);
#endif

}  // namespace barracuda::swan
