#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanComputeForce (SwanComputeForce.ftn90): the wave-induced force fx, fy
// (nverts) at the vertices of the unstructured grid: minus RHO*GRAV times
// the divergence of the radiation stresses, which are computed at the
// vertices from ac2 (MDC, MSC, nverts) and averaged over the cells, with
// the divergence taken over the centroid dual around each vertex. It stays
// zero at boundary vertices, at vertices with a dry cell around them, and
// where the dual's area is not positive (an error message).

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swancomputeforce(model::Modules& m, fortran::Io& io, float* fx_, float* fy_, const float* ac2_,
                      const float* dep2_, const float* hs_, const float* spcsig_,
                      const float* spcdir_);

}  // namespace barracuda::swan
