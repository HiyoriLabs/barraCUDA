#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGradWig (SwanQCM.ftn90): on an unstructured mesh, the Wigner
// distribution W(MKYC,MKXC,1) at vertex VS(1) and its gradient dwdx, dwdy
// there, by the Green-Gauss formula over the centroid dual: around the
// vertex, the distribution in the centroid of each cell and of the next cell
// counterclockwise, the mean of their vertices', is integrated along the
// edge between the centroids. All three are zero at a boundary vertex and
// when a cell has a dry vertex, and the gradient is zero where W is. A dual
// of no positive area gets an error message.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swangradwig(model::Modules& m, fortran::Io& io, float* w_, float* dwdx_, float* dwdy_,
                 const float* ac2_, const float* dep2_, const float* spcdir_, const float* spcsig_);

}  // namespace barracuda::swan
