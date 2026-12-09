#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanDiffPar (SwanDiffPar.ftn90): the diffraction parameter DIFPARAM and its
// gradients DIFPARDX and DIFPARDY at every vertex of an unstructured grid,
// after Holthuijsen et al. (2003), from the action densities ac2 at the MSC
// relative frequencies spcsig, at depths dep2. At each vertex deeper than
// DEPMIN with energy, the significant wave height and the mean wave number
// and group velocity of its spectrum (SwanIntgratSpc); at each interior vertex
// the divergence of the group velocity over the wave number times the wave
// height's gradient, by the Green-Gauss theorem over its centroid dual, the
// polygon through the centroids of the cells around it, which over the wave
// number, group velocity and wave height there gives delta and DIFPARAM
// sqrt(1 + delta); then DIFPARAM's gradients the same way. DIFPARAM is 1 where
// delta is -1 or less, at a boundary vertex, where a cell around the vertex
// has a dry vertex, and where the dual has no positive area; its gradients
// are zero at the last three. In spherical coordinates the gradients are per
// metre.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swandiffpar(model::Modules& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                 const float* spcsig_);

}  // namespace barracuda::swan
