#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FAC4WW (swancom4.ftn): the interpolation weights and index offsets of the
// Discrete Interaction Approximation for the quadruplets, with
// lambda = PQUAD(1). It returns the frequency ratio xis, snlc1 = 1/g**4 and
// the factors dal1..dal3, fills wwint(1..24), wwawg(1..8) and wwswg(1..8),
// sets the bounds MSC4MI, MSC4MA, MDC4MI and MDC4MA of the extended spectral
// work arrays, and reallocates AF11 over MSC4MI:MSC4MA with (sigma/2pi)**11.

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void fac4ww(model::Modules& m, fortran::Io& io, float& xis, float& snlc1, float& dal1, float& dal2,
            float& dal3, const float* spcsig_, int* wwint_, float* wwawg_, float* wwswg_);

#if defined(__CUDACC__)
// PQUAD(1) LAMBDA(idia) of the multiple DIA (QUAD 4), and FAC4WW's results
// for it, which depend only on the lambda, the frequencies and gravity, so
// the CUDA backend computes them on the host once per SWCOMP
// (backend/cuda/mdia.hpp): SOURCE loads them on a device in place of FAC4WW,
// which reallocates the module array AF11. They go to xis to dal3 on every
// lane, and from one lane to what the warp shares: wwint but its elements 13
// and 14, which RANGE4 sets next from the others, wwawg and wwswg, and m's
// PQUAD(1), MSC4MI to MDC4MA and view of AF11. A point that loads them notes
// it for the backend, which then gives the host the module state SWAN's loop
// leaves.
__device__ void load_dia_set(model::Sweep& m, int idia, float& xis, float& snlc1, float& dal1,
                             float& dal2, float& dal3, int* wwint_, float* wwawg_, float* wwswg_);
#endif

}  // namespace barracuda::swan
